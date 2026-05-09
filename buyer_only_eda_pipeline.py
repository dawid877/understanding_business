from __future__ import annotations

import itertools
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

PROCESSED_DIR = Path("processed_data")
EDA_DIR = PROCESSED_DIR / "buyer_only_eda"
PLOTS_DIR = EDA_DIR / "plots"
TABLES_DIR = EDA_DIR / "tables"
NOTEBOOK_PATH = Path("EDA_on_filtered_data.ipynb")

FEATURES_FOR_SEGMENTATION = [
    "PASSENGER_SEGMENT",
    "FLIGHT_TYPE",
    "FARE_BAND",
    "DTD_BAND",
    "first_rbd",
    "first_booking_class",
    "LOYALTY_FLAG",
    "MARKET",
    "LANGUAGE",
]


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


def load_buyer_subset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log("Loading processed tables")
    booking_columns = [
        "booking_id",
        "OND",
        "MARKET",
        "LANGUAGE",
        "FLIGHT_TYPE",
        "DTD",
        "BROWSER_TYPE",
        "FIRST_TOUCH_CHANNEL",
        "LAST_TOUCH_CHANNEL",
        "LOGIN_STATUS",
        "LOYALTY_FLAG",
        "FARE_YQ_TICKET",
        "PASSENGER_SEGMENT",
        "PASSENGER_TOTAL",
        "FARE_BAND",
        "DTD_BAND",
        "first_rbd",
        "first_booking_class",
        "segment_count",
        "sold_emd_count",
        "sold_emd_revenue",
        "emd_offer_count",
        "shown_recommended_count",
    ]
    booking_features_df = pd.read_parquet(
        PROCESSED_DIR / "booking_features_df.parquet",
        columns=booking_columns,
    )
    buyer_booking_features_df = booking_features_df.loc[
        booking_features_df["sold_emd_count"].gt(0)
    ].copy()

    buyer_ids = buyer_booking_features_df[["booking_id"]]
    emd_columns = [
        "booking_id",
        "emd_name",
        "emd_price",
        "sold",
        "is_recommended",
        "display_rank",
        "display_rank_among_offers",
        "recommendation_rank",
    ]
    emd_df = pd.read_parquet(PROCESSED_DIR / "emd_df.parquet", columns=emd_columns)
    buyer_emd_df = emd_df.merge(buyer_ids, on="booking_id", how="inner")
    sold_buyer_emd_df = buyer_emd_df.loc[buyer_emd_df["sold"].fillna(False)].copy()
    return buyer_booking_features_df, buyer_emd_df, sold_buyer_emd_df


def build_buyer_overview(
    buyer_booking_features_df: pd.DataFrame,
    buyer_emd_df: pd.DataFrame,
    sold_buyer_emd_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Building buyer overview")
    overall = pd.DataFrame(
        [
            {
                "buyer_bookings": int(len(buyer_booking_features_df)),
                "avg_sold_emd_count_per_buyer": float(
                    buyer_booking_features_df["sold_emd_count"].mean()
                ),
                "avg_ancillary_spend_per_buyer": float(
                    buyer_booking_features_df["sold_emd_revenue"].mean()
                ),
                "median_ancillary_spend_per_buyer": float(
                    buyer_booking_features_df["sold_emd_revenue"].median()
                ),
                "avg_emd_offers_seen_by_buyers": float(
                    buyer_booking_features_df["emd_offer_count"].mean()
                ),
                "offer_to_purchase_rate_within_buyer_bookings": float(
                    len(sold_buyer_emd_df) / len(buyer_emd_df)
                ),
            }
        ]
    )

    purchase_count_distribution = (
        buyer_booking_features_df["sold_emd_count"]
        .value_counts()
        .sort_index()
        .rename_axis("sold_emd_count")
        .reset_index(name="buyer_booking_count")
    )
    purchase_count_distribution["share_of_buyers"] = (
        purchase_count_distribution["buyer_booking_count"] / len(buyer_booking_features_df)
    )
    return overall, purchase_count_distribution


def build_buyer_product_summary(
    buyer_booking_features_df: pd.DataFrame,
    buyer_emd_df: pd.DataFrame,
    sold_buyer_emd_df: pd.DataFrame,
) -> pd.DataFrame:
    log("Building buyer product summary")
    buyer_count = len(buyer_booking_features_df)
    buyer_emd_df = buyer_emd_df.copy()
    buyer_emd_df["sold_int"] = buyer_emd_df["sold"].fillna(False).astype(int)
    buyer_emd_df["sold_revenue"] = np.where(
        buyer_emd_df["sold"].fillna(False), buyer_emd_df["emd_price"], 0.0
    )

    summary = (
        buyer_emd_df.groupby("emd_name", as_index=False)
        .agg(
            shown_in_buyer_bookings=("emd_name", "size"),
            sold_count=("sold_int", "sum"),
            sold_revenue=("sold_revenue", "sum"),
            avg_price=("emd_price", "mean"),
            avg_display_rank=("display_rank_among_offers", "mean"),
        )
        .sort_values("sold_count", ascending=False)
    )

    buyer_penetration = (
        sold_buyer_emd_df.groupby("emd_name")["booking_id"].nunique() / buyer_count
    ).rename("buyer_booking_penetration")
    summary = summary.merge(
        buyer_penetration.reset_index(),
        on="emd_name",
        how="left",
    )
    summary["buyer_booking_penetration"] = summary["buyer_booking_penetration"].fillna(0.0)
    summary["offer_to_purchase_rate_within_buyers"] = (
        summary["sold_count"] / summary["shown_in_buyer_bookings"]
    )
    summary["revenue_share_within_buyers"] = (
        summary["sold_revenue"] / summary["sold_revenue"].sum()
    )
    return summary


def build_recommendation_summary(buyer_emd_df: pd.DataFrame) -> pd.DataFrame:
    log("Building recommendation summary")
    work = buyer_emd_df.copy()
    work["sold_int"] = work["sold"].fillna(False).astype(int)
    summary = (
        work.groupby(["emd_name", "is_recommended"], as_index=False)
        .agg(
            shown_count=("emd_name", "size"),
            sold_count=("sold_int", "sum"),
            avg_price=("emd_price", "mean"),
        )
        .sort_values(["emd_name", "is_recommended"])
    )
    summary["offer_to_purchase_rate_within_buyers"] = (
        summary["sold_count"] / summary["shown_count"]
    )
    return summary


def build_segment_product_tables(
    buyer_booking_features_df: pd.DataFrame,
    sold_buyer_emd_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Building segment-product tables")
    join_columns = ["booking_id"] + FEATURES_FOR_SEGMENTATION
    sold_joined = sold_buyer_emd_df.merge(
        buyer_booking_features_df[join_columns],
        on="booking_id",
        how="left",
    )

    segment_rows = []
    mix_rows = []
    for feature_name in FEATURES_FOR_SEGMENTATION:
        segment_sizes = (
            buyer_booking_features_df.assign(
                feature_name=feature_name,
                feature_value=buyer_booking_features_df[feature_name].astype("string"),
            )
            .groupby(["feature_name", "feature_value"], dropna=False, as_index=False)
            .agg(
                buyer_bookings=("booking_id", "size"),
                avg_buyer_spend=("sold_emd_revenue", "mean"),
                avg_products_bought=("sold_emd_count", "mean"),
            )
        )

        segment_product = (
            sold_joined.assign(
                feature_name=feature_name,
                feature_value=sold_joined[feature_name].astype("string"),
            )
            .groupby(["feature_name", "feature_value", "emd_name"], dropna=False, as_index=False)
            .agg(
                purchase_rows=("emd_name", "size"),
                buyer_bookings_with_product=("booking_id", "nunique"),
                sold_revenue=("emd_price", "sum"),
                avg_price=("emd_price", "mean"),
            )
        )

        segment_product = segment_product.merge(
            segment_sizes,
            on=["feature_name", "feature_value"],
            how="left",
        )
        segment_product["buyer_penetration_for_product"] = (
            segment_product["buyer_bookings_with_product"] / segment_product["buyer_bookings"]
        )

        purchase_totals = (
            segment_product.groupby(["feature_name", "feature_value"])["purchase_rows"].transform("sum")
        )
        segment_product["share_of_segment_purchases"] = (
            segment_product["purchase_rows"] / purchase_totals
        )
        segment_rows.append(segment_product)

        segment_mix = segment_product[
            [
                "feature_name",
                "feature_value",
                "emd_name",
                "purchase_rows",
                "share_of_segment_purchases",
                "buyer_penetration_for_product",
                "buyer_bookings",
            ]
        ].copy()
        mix_rows.append(segment_mix)

    segment_product_summary = pd.concat(segment_rows, ignore_index=True)
    segment_mix_summary = pd.concat(mix_rows, ignore_index=True)
    return segment_product_summary, segment_mix_summary


def build_top_product_per_segment(
    segment_product_summary: pd.DataFrame,
) -> pd.DataFrame:
    filtered = segment_product_summary.loc[segment_product_summary["buyer_bookings"].ge(200)].copy()
    filtered = filtered.sort_values(
        ["feature_name", "feature_value", "buyer_penetration_for_product", "purchase_rows"],
        ascending=[True, True, False, False],
    )
    top_table = filtered.groupby(["feature_name", "feature_value"], as_index=False).head(1)
    return top_table.reset_index(drop=True)


def build_route_product_summary(
    buyer_booking_features_df: pd.DataFrame,
    sold_buyer_emd_df: pd.DataFrame,
) -> pd.DataFrame:
    log("Building route-product summary")
    sold_joined = sold_buyer_emd_df.merge(
        buyer_booking_features_df[["booking_id", "OND", "sold_emd_revenue"]],
        on="booking_id",
        how="left",
    )
    route_sizes = (
        buyer_booking_features_df.groupby("OND", as_index=False)
        .agg(
            buyer_bookings=("booking_id", "size"),
            avg_buyer_spend=("sold_emd_revenue", "mean"),
        )
    )
    route_products = (
        sold_joined.groupby(["OND", "emd_name"], as_index=False)
        .agg(
            purchase_rows=("emd_name", "size"),
            buyer_bookings_with_product=("booking_id", "nunique"),
            sold_revenue=("emd_price", "sum"),
        )
        .merge(route_sizes, on="OND", how="left")
    )
    route_products["buyer_penetration_for_product"] = (
        route_products["buyer_bookings_with_product"] / route_products["buyer_bookings"]
    )
    return route_products


def build_association_outputs(
    buyer_booking_features_df: pd.DataFrame,
    sold_buyer_emd_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log("Building association outputs")
    sold_basket_matrix = pd.crosstab(
        sold_buyer_emd_df["booking_id"],
        sold_buyer_emd_df["emd_name"],
    ).clip(upper=1)
    sold_basket_matrix = sold_basket_matrix.reindex(
        columns=sorted(sold_buyer_emd_df["emd_name"].dropna().unique()),
        fill_value=0,
    )
    buyer_count = len(buyer_booking_features_df)

    exact_bundles = (
        sold_basket_matrix.apply(
            lambda row: "|".join(row.index[row.eq(1)].tolist()),
            axis=1,
        )
        .value_counts()
        .rename_axis("sold_bundle")
        .reset_index(name="buyer_booking_count")
    )
    exact_bundles["share_of_buyers"] = exact_bundles["buyer_booking_count"] / buyer_count

    support_counts = sold_basket_matrix.sum(axis=0)
    co_matrix = sold_basket_matrix.T.dot(sold_basket_matrix)

    rules = []
    products = list(sold_basket_matrix.columns)
    for antecedent, consequent in itertools.permutations(products, 2):
        antecedent_count = int(support_counts[antecedent])
        consequent_count = int(support_counts[consequent])
        pair_count = int(co_matrix.loc[antecedent, consequent])
        if antecedent_count == 0 or consequent_count == 0:
            continue
        support = pair_count / buyer_count
        confidence = pair_count / antecedent_count
        consequent_support = consequent_count / buyer_count
        lift = confidence / consequent_support if consequent_support else np.nan
        rules.append(
            {
                "antecedent": antecedent,
                "consequent": consequent,
                "pair_booking_count": pair_count,
                "support_among_buyers": support,
                "confidence": confidence,
                "lift": lift,
            }
        )

    association_rules = pd.DataFrame(rules).sort_values(
        ["lift", "pair_booking_count"],
        ascending=[False, False],
    )
    lift_heatmap = association_rules.pivot(
        index="antecedent",
        columns="consequent",
        values="lift",
    )
    return exact_bundles, association_rules, lift_heatmap


def save_tables(
    overall: pd.DataFrame,
    purchase_count_distribution: pd.DataFrame,
    buyer_product_summary: pd.DataFrame,
    recommendation_summary: pd.DataFrame,
    segment_product_summary: pd.DataFrame,
    segment_mix_summary: pd.DataFrame,
    top_product_per_segment: pd.DataFrame,
    route_product_summary: pd.DataFrame,
    exact_bundles: pd.DataFrame,
    association_rules: pd.DataFrame,
    lift_heatmap: pd.DataFrame,
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(TABLES_DIR / "buyer_overview.csv", index=False)
    purchase_count_distribution.to_csv(TABLES_DIR / "buyer_purchase_count_distribution.csv", index=False)
    buyer_product_summary.to_csv(TABLES_DIR / "buyer_product_summary.csv", index=False)
    recommendation_summary.to_csv(TABLES_DIR / "buyer_recommendation_summary.csv", index=False)
    segment_product_summary.to_csv(TABLES_DIR / "buyer_segment_product_summary.csv", index=False)
    segment_mix_summary.to_csv(TABLES_DIR / "buyer_segment_mix_summary.csv", index=False)
    top_product_per_segment.to_csv(TABLES_DIR / "buyer_top_product_per_segment.csv", index=False)
    route_product_summary.to_csv(TABLES_DIR / "buyer_route_product_summary.csv", index=False)
    exact_bundles.to_csv(TABLES_DIR / "buyer_exact_bundles.csv", index=False)
    association_rules.to_csv(TABLES_DIR / "buyer_association_rules.csv", index=False)
    lift_heatmap.to_csv(TABLES_DIR / "buyer_association_lift_heatmap.csv")


def plot_outputs(
    purchase_count_distribution: pd.DataFrame,
    buyer_product_summary: pd.DataFrame,
    recommendation_summary: pd.DataFrame,
    segment_product_summary: pd.DataFrame,
    route_product_summary: pd.DataFrame,
    lift_heatmap: pd.DataFrame,
) -> None:
    log("Generating plots")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(
        purchase_count_distribution,
        x="sold_emd_count",
        y="share_of_buyers",
        color="#4C78A8",
        ax=ax,
    )
    ax.set_title("How Many EMDs Buyers Purchased")
    ax.set_xlabel("Number of purchased EMDs")
    ax.set_ylabel("Share of buyers")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_buyer_purchase_count_distribution.png", dpi=160)
    plt.close(fig)

    plot_df = buyer_product_summary.melt(
        id_vars="emd_name",
        value_vars=["shown_in_buyer_bookings", "sold_count"],
        var_name="metric",
        value_name="count",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(plot_df, x="emd_name", y="count", hue="metric", ax=ax)
    ax.set_title("EMDs Shown vs Purchased Within Buyer Bookings")
    ax.set_xlabel("")
    ax.set_ylabel("Count")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_shown_vs_purchased_within_buyers.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        buyer_product_summary.sort_values("buyer_booking_penetration", ascending=False),
        x="buyer_booking_penetration",
        y="emd_name",
        color="#F58518",
        ax=ax,
    )
    ax.set_title("Share of Buyer Bookings Purchasing Each EMD")
    ax.set_xlabel("Buyer-booking penetration")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_buyer_penetration_by_product.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        recommendation_summary,
        x="emd_name",
        y="offer_to_purchase_rate_within_buyers",
        hue="is_recommended",
        ax=ax,
    )
    ax.set_title("Purchase Rate by Product and Recommendation Status Within Buyer Bookings")
    ax.set_xlabel("")
    ax.set_ylabel("Offer-to-purchase rate")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_recommendation_effectiveness_within_buyers.png", dpi=160)
    plt.close(fig)

    def save_heatmap(feature_name: str, file_name: str, title: str) -> None:
        subset = segment_product_summary.loc[
            segment_product_summary["feature_name"].eq(feature_name)
            & segment_product_summary["buyer_bookings"].ge(200)
        ]
        heatmap_df = subset.pivot(
            index="feature_value",
            columns="emd_name",
            values="buyer_penetration_for_product",
        ).fillna(0.0)
        fig, ax = plt.subplots(figsize=(10, max(4, 0.5 * len(heatmap_df))))
        sns.heatmap(heatmap_df, annot=True, fmt=".1%", cmap="YlGnBu", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / file_name, dpi=160)
        plt.close(fig)

    save_heatmap(
        "PASSENGER_SEGMENT",
        "05_passenger_segment_heatmap.png",
        "Buyer Penetration by Passenger Segment and EMD",
    )
    save_heatmap(
        "FLIGHT_TYPE",
        "06_flight_type_heatmap.png",
        "Buyer Penetration by Flight Type and EMD",
    )
    save_heatmap(
        "FARE_BAND",
        "07_fare_band_heatmap.png",
        "Buyer Penetration by Fare Band and EMD",
    )
    save_heatmap(
        "DTD_BAND",
        "08_dtd_band_heatmap.png",
        "Buyer Penetration by DTD Band and EMD",
    )

    mix_subset = segment_product_summary.loc[
        segment_product_summary["feature_name"].eq("PASSENGER_SEGMENT")
        & segment_product_summary["buyer_bookings"].ge(500)
    ].copy()
    mix_pivot = mix_subset.pivot(
        index="feature_value",
        columns="emd_name",
        values="share_of_segment_purchases",
    ).fillna(0.0)
    mix_pivot = mix_pivot.loc[mix_pivot.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(12, 7))
    mix_pivot.plot(kind="barh", stacked=True, ax=ax, colormap="tab20c")
    ax.set_title("Purchased EMD Mix by Passenger Segment")
    ax.set_xlabel("Share of purchased EMD rows")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(title="EMD", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "09_passenger_segment_purchase_mix.png", dpi=160)
    plt.close(fig)

    top_routes = (
        route_product_summary.loc[route_product_summary["buyer_bookings"].ge(500)]
        .sort_values(["OND", "buyer_penetration_for_product"], ascending=[True, False])
        .groupby("OND", as_index=False)
        .head(1)
        .sort_values("buyer_penetration_for_product", ascending=False)
        .head(20)
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(
        top_routes,
        x="buyer_penetration_for_product",
        y="OND",
        hue="emd_name",
        dodge=False,
        ax=ax,
    )
    ax.set_title("Top Purchased EMD in Major Buyer Routes")
    ax.set_xlabel("Buyer-booking penetration")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(title="Top EMD", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "10_top_emd_by_major_route.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(lift_heatmap, annot=True, fmt=".2f", cmap="mako", ax=ax)
    ax.set_title("Association Rule Lift Among Buyer Baskets")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "11_buyer_association_lift_heatmap.png", dpi=160)
    plt.close(fig)


def write_summary_markdown(
    overall: pd.DataFrame,
    buyer_product_summary: pd.DataFrame,
    recommendation_summary: pd.DataFrame,
    top_product_per_segment: pd.DataFrame,
    exact_bundles: pd.DataFrame,
    association_rules: pd.DataFrame,
) -> None:
    log("Writing summary markdown")
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    overall_row = overall.iloc[0]
    top_penetration = buyer_product_summary.sort_values(
        "buyer_booking_penetration", ascending=False
    ).head(3)
    top_revenue = buyer_product_summary.sort_values("sold_revenue", ascending=False).head(3)

    recommendation_uplift = (
        recommendation_summary.pivot(
            index="emd_name",
            columns="is_recommended",
            values="offer_to_purchase_rate_within_buyers",
        )
        .fillna(0.0)
    )
    if True not in recommendation_uplift.columns:
        recommendation_uplift[True] = 0.0
    if False not in recommendation_uplift.columns:
        recommendation_uplift[False] = 0.0
    recommendation_uplift["uplift_pp"] = (
        recommendation_uplift[True] - recommendation_uplift[False]
    ) * 100
    recommendation_uplift = recommendation_uplift.sort_values("uplift_pp", ascending=False)

    strongest_rules = association_rules.loc[
        association_rules["pair_booking_count"].ge(25)
    ].head(8)

    lines = [
        "# Buyer-Only EDA Summary",
        "",
        "This notebook looks only at bookings that purchased at least one EMD. It is useful for understanding buyer preferences, baskets, and product mix, but it should not replace the full-data conversion notebook.",
        "",
        "## 1. Buyer subset overview",
        "",
        f"- Buyer bookings analyzed: **{int(overall_row['buyer_bookings'])}**.",
        f"- Average purchased EMD count per buyer: **{overall_row['avg_sold_emd_count_per_buyer']:.2f}**.",
        f"- Average ancillary spend per buyer: **{overall_row['avg_ancillary_spend_per_buyer']:.2f}**.",
        f"- Offer-to-purchase rate within buyer bookings: **{overall_row['offer_to_purchase_rate_within_buyer_bookings']:.2%}**.",
        "",
        "## 2. Which EMDs dominate among buyers",
        "",
        "Highest buyer-booking penetration:",
    ]
    for _, row in top_penetration.iterrows():
        lines.append(
            f"- {row['emd_name']}: purchased in {row['buyer_booking_penetration']:.2%} of buyer bookings."
        )
    lines.extend(["", "Top revenue contributors within buyers:"])
    for _, row in top_revenue.iterrows():
        lines.append(
            f"- {row['emd_name']}: revenue {row['sold_revenue']:.2f}, share {row['revenue_share_within_buyers']:.2%}."
        )
    lines.extend(["", "## 3. Recommendation behavior within buyer bookings", ""])
    for emd_name, row in recommendation_uplift.head(4).iterrows():
        lines.append(
            f"- {emd_name}: recommended uplift {row['uplift_pp']:.2f} percentage points."
        )
    lines.extend(["", "## 4. Segment-level preferences", ""])
    featured_segments = top_product_per_segment.loc[
        top_product_per_segment["feature_name"].isin(
            ["PASSENGER_SEGMENT", "FLIGHT_TYPE", "FARE_BAND", "DTD_BAND"]
        )
    ].head(12)
    for _, row in featured_segments.iterrows():
        lines.append(
            f"- {row['feature_name']} = {row['feature_value']}: top purchased EMD is "
            f"{row['emd_name']} with buyer penetration {row['buyer_penetration_for_product']:.2%}."
        )
    lines.extend(["", "## 5. Basket and affinity patterns", ""])
    for _, row in exact_bundles.head(10).iterrows():
        lines.append(
            f"- Bundle `{row['sold_bundle']}` appears in {int(row['buyer_booking_count'])} buyer bookings "
            f"({row['share_of_buyers']:.2%} of buyers)."
        )
    lines.extend(["", "Strongest pairwise associations with at least 25 buyer bookings:"])
    for _, row in strongest_rules.iterrows():
        lines.append(
            f"- {row['antecedent']} -> {row['consequent']}: confidence {row['confidence']:.2%}, "
            f"lift {row['lift']:.2f}, support among buyers {row['support_among_buyers']:.2%}."
        )
    lines.extend(
        [
            "",
            "## 6. Practical reading",
            "",
            "- This subset tells us what buyers choose once they are already in the ancillary-buying population.",
            "- It is especially useful for cross-sell design, bundle ideas, and segment-level preference maps.",
            "- It should be paired with the full-data notebook whenever we want to compare buyers vs non-buyers.",
        ]
    )

    (EDA_DIR / "buyer_only_summary.md").write_text("\n".join(lines), encoding="utf-8")


def build_notebook() -> None:
    log("Building buyer-only notebook")
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# EDA On Filtered Data\n\n"
            "This notebook focuses only on bookings that purchased at least one EMD. "
            "It complements the full Problem 1 notebook and should be interpreted as a buyer-only lens, not as the final modeling base."
        ),
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "from IPython.display import Image, Markdown, display"
        ),
        nbf.v4.new_code_cell(
            "buyer_overview = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_overview.csv')\n"
            "buyer_purchase_count_distribution = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_purchase_count_distribution.csv')\n"
            "buyer_product_summary = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_product_summary.csv')\n"
            "buyer_recommendation_summary = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_recommendation_summary.csv')\n"
            "buyer_segment_product_summary = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_segment_product_summary.csv')\n"
            "buyer_top_product_per_segment = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_top_product_per_segment.csv')\n"
            "buyer_association_rules = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_association_rules.csv')\n"
            "buyer_exact_bundles = pd.read_csv('processed_data/buyer_only_eda/tables/buyer_exact_bundles.csv')"
        ),
        nbf.v4.new_markdown_cell("## Summary"),
        nbf.v4.new_code_cell(
            "display(Markdown(open('processed_data/buyer_only_eda/buyer_only_summary.md', encoding='utf-8').read()))"
        ),
        nbf.v4.new_markdown_cell("## Buyer overview"),
        nbf.v4.new_code_cell(
            "display(buyer_overview)\n"
            "display(buyer_purchase_count_distribution)\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/01_buyer_purchase_count_distribution.png'))"
        ),
        nbf.v4.new_markdown_cell("## Product performance within buyer bookings"),
        nbf.v4.new_code_cell(
            "display(buyer_product_summary)\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/02_shown_vs_purchased_within_buyers.png'))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/03_buyer_penetration_by_product.png'))"
        ),
        nbf.v4.new_markdown_cell("## Recommendation effectiveness within buyer bookings"),
        nbf.v4.new_code_cell(
            "display(buyer_recommendation_summary)\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/04_recommendation_effectiveness_within_buyers.png'))"
        ),
        nbf.v4.new_markdown_cell("## Segment-level product preferences"),
        nbf.v4.new_code_cell(
            "display(buyer_top_product_per_segment.head(30))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/05_passenger_segment_heatmap.png'))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/06_flight_type_heatmap.png'))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/07_fare_band_heatmap.png'))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/08_dtd_band_heatmap.png'))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/09_passenger_segment_purchase_mix.png'))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/10_top_emd_by_major_route.png'))"
        ),
        nbf.v4.new_markdown_cell("## Basket analysis and association rules"),
        nbf.v4.new_code_cell(
            "display(buyer_exact_bundles.head(20))\n"
            "display(buyer_association_rules.head(20))\n"
            "display(Image(filename='processed_data/buyer_only_eda/plots/11_buyer_association_lift_heatmap.png'))"
        ),
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.13",
    }
    NOTEBOOK_PATH.write_text(nbf.writes(nb), encoding="utf-8")


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    buyer_booking_features_df, buyer_emd_df, sold_buyer_emd_df = load_buyer_subset()
    overall, purchase_count_distribution = build_buyer_overview(
        buyer_booking_features_df, buyer_emd_df, sold_buyer_emd_df
    )
    buyer_product_summary = build_buyer_product_summary(
        buyer_booking_features_df, buyer_emd_df, sold_buyer_emd_df
    )
    recommendation_summary = build_recommendation_summary(buyer_emd_df)
    segment_product_summary, segment_mix_summary = build_segment_product_tables(
        buyer_booking_features_df, sold_buyer_emd_df
    )
    top_product_per_segment = build_top_product_per_segment(segment_product_summary)
    route_product_summary = build_route_product_summary(
        buyer_booking_features_df, sold_buyer_emd_df
    )
    exact_bundles, association_rules, lift_heatmap = build_association_outputs(
        buyer_booking_features_df, sold_buyer_emd_df
    )

    save_tables(
        overall,
        purchase_count_distribution,
        buyer_product_summary,
        recommendation_summary,
        segment_product_summary,
        segment_mix_summary,
        top_product_per_segment,
        route_product_summary,
        exact_bundles,
        association_rules,
        lift_heatmap,
    )
    plot_outputs(
        purchase_count_distribution,
        buyer_product_summary,
        recommendation_summary,
        segment_product_summary,
        route_product_summary,
        lift_heatmap,
    )
    write_summary_markdown(
        overall,
        buyer_product_summary,
        recommendation_summary,
        top_product_per_segment,
        exact_bundles,
        association_rules,
    )
    build_notebook()
    log("Buyer-only EDA pipeline finished")


if __name__ == "__main__":
    main()
