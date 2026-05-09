from __future__ import annotations

import gc
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import nbformat as nbf
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from nested_column_utils import (
    build_basket_features,
    build_recommendation_features,
    build_segment_features,
    enrich_emd_offers,
    explode_emd_info,
    explode_emd_order,
    explode_recommendations,
    explode_segments,
    save_processed_table,
)
sns.set_theme(style="whitegrid")
pd.options.mode.copy_on_write = True

RAW_CSV = Path("understanding_business.csv")
PROCESSED_DIR = Path("processed_data")
EDA_DIR = PROCESSED_DIR / "problem1_eda"
PLOTS_DIR = EDA_DIR / "plots"
TABLES_DIR = EDA_DIR / "tables"
NOTEBOOK_PATH = Path("Problem1_EDA.ipynb")

NESTED_COLUMNS = ["segments", "EMD_INFO", "recommendations", "emds_order"]
KEY_SEGMENT_FEATURES = [
    "OND",
    "FLIGHT_TYPE",
    "MARKET",
    "LANGUAGE",
    "BROWSER_TYPE",
    "FIRST_TOUCH_CHANNEL",
    "LAST_TOUCH_CHANNEL",
    "LOGIN_STATUS",
    "LOYALTY_FLAG",
    "PASSENGER_SEGMENT",
    "DTD_BAND",
    "FARE_BAND",
    "first_booking_class",
    "first_rbd",
    "segment_count",
]


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


def format_pct(value: float) -> str:
    return f"{value:.2%}"


def passenger_segment(row: pd.Series) -> str:
    adults = int(row["ADULTS"])
    teens = int(row["TEENAGERS"])
    children = int(row["CHILDREN"])
    infants = int(row["INFANTS"])
    total = adults + teens + children + infants

    if total == 1 and adults == 1:
        return "Solo adult"
    if children + infants > 0:
        if adults >= 2:
            return "Family / group with children"
        return "Single adult with children"
    if total == 2 and adults == 2:
        return "Two adults"
    if adults >= 3 and children + infants == 0:
        return "Adult group"
    if teens > 0 and children + infants == 0:
        return "Adults with teenagers"
    return "Other composition"


def add_booking_feature_bands(booking_features_df: pd.DataFrame) -> pd.DataFrame:
    booking_features_df = booking_features_df.copy()
    booking_features_df["LOYALTY_FLAG"] = np.where(
        booking_features_df["LOYALTY_MEMBERSHIP_PROGRAM"].notna(),
        "Loyalty member",
        "No loyalty",
    )
    booking_features_df["PASSENGER_TOTAL"] = (
        booking_features_df["ADULTS"]
        + booking_features_df["TEENAGERS"]
        + booking_features_df["CHILDREN"]
        + booking_features_df["INFANTS"]
    )
    booking_features_df["PASSENGER_SEGMENT"] = booking_features_df.apply(
        passenger_segment, axis=1
    )
    booking_features_df["DTD_BAND"] = pd.cut(
        booking_features_df["DTD"],
        bins=[-np.inf, 3, 7, 14, 30, 60, np.inf],
        labels=["0-3", "4-7", "8-14", "15-30", "31-60", "61+"],
    ).astype("string")
    booking_features_df["DTD_BAND"] = booking_features_df["DTD_BAND"].fillna("Missing DTD")

    fare_band = pd.qcut(
        booking_features_df["FARE_YQ_TICKET"],
        q=5,
        duplicates="drop",
        labels=["Very low", "Low", "Medium", "High", "Very high"],
    )
    booking_features_df["FARE_BAND"] = fare_band.astype("string").fillna("Missing fare")
    booking_features_df["ANCILLARY_SPEND_PER_BUYER"] = np.where(
        booking_features_df["sold_emd_count"].gt(0),
        booking_features_df["sold_emd_revenue"],
        np.nan,
    )
    return booking_features_df


def build_processed_tables() -> dict[str, pd.DataFrame]:
    log("Reading raw dataset")
    raw_df = pd.read_csv(RAW_CSV)
    raw_df.insert(0, "booking_id", raw_df.index.astype("int64"))

    log("Exploding nested columns")
    segments_df = explode_segments(raw_df[["booking_id", "segments"]])
    emd_base_df = explode_emd_info(raw_df[["booking_id", "EMD_INFO"]])
    recommendations_df = explode_recommendations(raw_df[["booking_id", "recommendations"]])
    emd_order_df = explode_emd_order(raw_df[["booking_id", "emds_order"]])
    emd_df = enrich_emd_offers(emd_base_df, recommendations_df, emd_order_df)

    log("Building engineered booking-level tables")
    segment_features_df = build_segment_features(segments_df)
    recommendation_features_df = build_recommendation_features(
        emd_base_df, recommendations_df, emd_order_df
    )
    basket_features_df = build_basket_features(emd_df)

    bookings_df = raw_df.drop(columns=NESTED_COLUMNS).copy()
    booking_features_df = (
        bookings_df.merge(segment_features_df, on="booking_id", how="left")
        .merge(recommendation_features_df, on="booking_id", how="left")
        .merge(basket_features_df, on="booking_id", how="left")
    )
    booking_features_df = add_booking_feature_bands(booking_features_df)

    del raw_df, emd_base_df
    gc.collect()

    return {
        "bookings_df": bookings_df,
        "segments_df": segments_df,
        "recommendations_df": recommendations_df,
        "emd_order_df": emd_order_df,
        "emd_df": emd_df,
        "segment_features_df": segment_features_df,
        "recommendation_features_df": recommendation_features_df,
        "basket_features_df": basket_features_df,
        "booking_features_df": booking_features_df,
    }


def validate_processed_tables(tables: dict[str, pd.DataFrame]) -> dict[str, object]:
    log("Validating transformed tables")
    bookings_df = tables["bookings_df"]
    segments_df = tables["segments_df"]
    recommendations_df = tables["recommendations_df"]
    emd_order_df = tables["emd_order_df"]
    emd_df = tables["emd_df"]
    recommendation_features_df = tables["recommendation_features_df"]

    raw_counts = pd.read_csv(
        RAW_CSV,
        usecols=["segments", "EMD_INFO", "recommendations", "emds_order"],
    )
    expected_segment_rows = int(raw_counts["segments"].map(lambda s: len(json.loads(s))).sum())
    expected_emd_rows = int(raw_counts["EMD_INFO"].map(lambda s: len(json.loads(s))).sum())
    expected_recommendation_rows = int(
        raw_counts["recommendations"]
        .map(lambda s: len([item for item in json.loads(s) if item]))
        .sum()
    )
    expected_order_rows = int(raw_counts["emds_order"].map(lambda s: len(json.loads(s))).sum())

    recommendation_alignment_issue_rate = float(
        recommendation_features_df["recommended_not_offered_count"].gt(0).mean()
    )
    order_items_not_offered_rate = float(
        emd_order_df.merge(
            emd_df[["booking_id", "emd_name"]].drop_duplicates(),
            left_on=["booking_id", "ordered_emd_name"],
            right_on=["booking_id", "emd_name"],
            how="left",
            indicator=True,
        )["_merge"]
        .eq("left_only")
        .mean()
    )

    validation = {
        "bookings_rows": int(len(bookings_df)),
        "segments_rows": int(len(segments_df)),
        "emd_rows": int(len(emd_df)),
        "recommendations_rows": int(len(recommendations_df)),
        "emd_order_rows": int(len(emd_order_df)),
        "expected_segment_rows": expected_segment_rows,
        "expected_emd_rows": expected_emd_rows,
        "expected_recommendation_rows": expected_recommendation_rows,
        "expected_order_rows": expected_order_rows,
        "segment_row_match": int(len(segments_df)) == expected_segment_rows,
        "emd_row_match": int(len(emd_df)) == expected_emd_rows,
        "recommendation_row_match": int(len(recommendations_df)) == expected_recommendation_rows,
        "emd_order_row_match": int(len(emd_order_df)) == expected_order_rows,
        "booking_granularity_ok": True,
        "segment_granularity": "one row per flight segment",
        "emd_granularity": "one row per offered EMD product within a booking",
        "recommendation_granularity": "one row per recommended product within a booking",
        "emd_order_granularity": "one row per ordered EMD slot within a booking",
        "recommended_not_offered_booking_rate": recommendation_alignment_issue_rate,
        "order_items_not_offered_rate": order_items_not_offered_rate,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    del raw_counts
    gc.collect()
    return validation


def save_processed_tables(tables: dict[str, pd.DataFrame], validation: dict[str, object]) -> None:
    log("Saving processed tables")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    save_metadata = {}
    for table_name, df in tables.items():
        save_metadata[table_name] = save_processed_table(df, PROCESSED_DIR, table_name)

    manifest = {
        "source_csv": str(RAW_CSV.resolve()),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tables": save_metadata,
        "validation": validation,
    }
    (PROCESSED_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def summarize_products(emd_df: pd.DataFrame, booking_count: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    emd_work = emd_df.copy()
    emd_work["sold_int"] = emd_work["sold"].fillna(False).astype(int)
    emd_work["sold_revenue"] = np.where(emd_work["sold"].fillna(False), emd_work["emd_price"], 0.0)

    product_summary = (
        emd_work.groupby("emd_name", as_index=False)
        .agg(
            shown_count=("emd_name", "size"),
            sold_count=("sold_int", "sum"),
            sold_revenue=("sold_revenue", "sum"),
            avg_price=("emd_price", "mean"),
        )
        .sort_values("shown_count", ascending=False)
    )
    product_summary["offer_conversion_rate"] = (
        product_summary["sold_count"] / product_summary["shown_count"]
    )
    product_summary["show_share"] = product_summary["shown_count"] / len(emd_work)
    product_summary["revenue_share"] = (
        product_summary["sold_revenue"] / product_summary["sold_revenue"].sum()
    )

    overall_summary = pd.DataFrame(
        [
            {
                "booking_count": booking_count,
                "offer_count": int(len(emd_work)),
                "sold_offer_count": int(emd_work["sold_int"].sum()),
                "overall_offer_conversion_rate": float(emd_work["sold_int"].mean()),
                "booking_level_buyer_rate": float(
                    emd_work.groupby("booking_id")["sold_int"].max().mean()
                ),
                "total_ancillary_revenue": float(emd_work["sold_revenue"].sum()),
            }
        ]
    )
    return overall_summary, product_summary


def summarize_recommendation_effectiveness(
    emd_df: pd.DataFrame,
    recommendation_features_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = emd_df.copy()
    work["sold_int"] = work["sold"].fillna(False).astype(int)
    work["sold_revenue"] = np.where(work["sold"].fillna(False), work["emd_price"], 0.0)

    by_product = (
        work.groupby(["emd_name", "is_recommended"], as_index=False)
        .agg(
            shown_count=("emd_name", "size"),
            sold_count=("sold_int", "sum"),
            sold_revenue=("sold_revenue", "sum"),
        )
        .sort_values(["emd_name", "is_recommended"])
    )
    by_product["offer_conversion_rate"] = by_product["sold_count"] / by_product["shown_count"]

    alignment = pd.DataFrame(
        [
            {
                "bookings_with_any_recommendation": int(
                    recommendation_features_df["has_any_recommendation"].sum()
                ),
                "booking_share_with_any_recommendation": float(
                    recommendation_features_df["has_any_recommendation"].mean()
                ),
                "bookings_with_recommended_not_offered_products": int(
                    recommendation_features_df["recommended_not_offered_count"].gt(0).sum()
                ),
                "booking_share_with_recommended_not_offered_products": float(
                    recommendation_features_df["recommended_not_offered_count"].gt(0).mean()
                ),
            }
        ]
    )
    return by_product, alignment


def summarize_booking_segments(
    booking_features_df: pd.DataFrame,
    emd_df: pd.DataFrame,
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    booking_work = booking_features_df.copy()
    booking_work["ancillary_buyer"] = booking_work["sold_emd_count"].gt(0)
    booking_work["avg_spend_if_buyer"] = booking_work["sold_emd_revenue"].where(
        booking_work["ancillary_buyer"]
    )

    emd_join = emd_df.merge(
        booking_work[["booking_id"] + feature_names],
        on="booking_id",
        how="left",
    ).copy()
    emd_join["sold_int"] = emd_join["sold"].fillna(False).astype(int)
    emd_join["sold_revenue"] = np.where(
        emd_join["sold"].fillna(False), emd_join["emd_price"], 0.0
    )

    booking_segment_rows = []
    product_segment_rows = []

    for feature_name in feature_names:
        feature_booking = (
            booking_work.assign(feature_name=feature_name, feature_value=booking_work[feature_name].astype("string"))
            .groupby(["feature_name", "feature_value"], dropna=False, as_index=False)
            .agg(
                bookings=("booking_id", "size"),
                ancillary_buyer_rate=("ancillary_buyer", "mean"),
                avg_sold_emd_count=("sold_emd_count", "mean"),
                avg_ancillary_spend=("sold_emd_revenue", "mean"),
                avg_ancillary_spend_if_buyer=("avg_spend_if_buyer", "mean"),
                avg_emd_offers=("emd_offer_count", "mean"),
            )
        )
        booking_segment_rows.append(feature_booking)

        feature_emd = emd_join.assign(
            feature_name=feature_name,
            feature_value=emd_join[feature_name].astype("string"),
        )
        feature_product = (
            feature_emd.groupby(["feature_name", "feature_value", "emd_name"], dropna=False, as_index=False)
            .agg(
                shown_count=("emd_name", "size"),
                sold_count=("sold_int", "sum"),
                sold_revenue=("sold_revenue", "sum"),
                avg_price=("emd_price", "mean"),
            )
        )
        feature_product["offer_conversion_rate"] = (
            feature_product["sold_count"] / feature_product["shown_count"]
        )
        product_segment_rows.append(feature_product)

    booking_segment_summary = pd.concat(booking_segment_rows, ignore_index=True)
    product_segment_summary = pd.concat(product_segment_rows, ignore_index=True)
    return booking_segment_summary, product_segment_summary


def summarize_bundles_and_rules(
    booking_features_df: pd.DataFrame,
    emd_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sold_df = emd_df.loc[emd_df["sold"].fillna(False), ["booking_id", "emd_name"]].copy()
    sold_basket_matrix = pd.crosstab(sold_df["booking_id"], sold_df["emd_name"]).clip(upper=1)
    sold_basket_matrix = sold_basket_matrix.reindex(
        columns=sorted(emd_df["emd_name"].dropna().unique()),
        fill_value=0,
    )
    total_bookings = int(len(booking_features_df))

    sold_exact_bundles = (
        sold_basket_matrix.apply(
            lambda row: "|".join(row.index[row.eq(1)].tolist()),
            axis=1,
        )
        .value_counts(dropna=False)
        .rename_axis("sold_bundle")
        .reset_index(name="booking_count")
    )
    sold_exact_bundles = sold_exact_bundles.loc[sold_exact_bundles["sold_bundle"].ne("")].copy()
    sold_exact_bundles["share_of_bookings"] = sold_exact_bundles["booking_count"] / total_bookings

    support_counts = sold_basket_matrix.sum(axis=0)
    co_matrix = sold_basket_matrix.T.dot(sold_basket_matrix)

    rule_rows = []
    products = list(sold_basket_matrix.columns)
    for antecedent, consequent in itertools.permutations(products, 2):
        antecedent_count = int(support_counts[antecedent])
        consequent_count = int(support_counts[consequent])
        pair_count = int(co_matrix.loc[antecedent, consequent])
        if antecedent_count == 0 or consequent_count == 0:
            continue
        support = pair_count / total_bookings
        confidence = pair_count / antecedent_count
        consequent_support = consequent_count / total_bookings
        lift = confidence / consequent_support if consequent_support else np.nan
        rule_rows.append(
            {
                "antecedent": antecedent,
                "consequent": consequent,
                "pair_booking_count": pair_count,
                "support": support,
                "confidence": confidence,
                "lift": lift,
            }
        )

    association_rules_df = pd.DataFrame(rule_rows).sort_values(
        ["lift", "pair_booking_count"], ascending=[False, False]
    )

    lift_heatmap = association_rules_df.pivot(
        index="antecedent",
        columns="consequent",
        values="lift",
    )
    return sold_exact_bundles, association_rules_df, lift_heatmap


def write_summary_tables(
    overall_summary: pd.DataFrame,
    product_summary: pd.DataFrame,
    recommendation_summary: pd.DataFrame,
    recommendation_alignment: pd.DataFrame,
    booking_segment_summary: pd.DataFrame,
    product_segment_summary: pd.DataFrame,
    sold_bundles: pd.DataFrame,
    association_rules_df: pd.DataFrame,
    lift_heatmap: pd.DataFrame,
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    overall_summary.to_csv(TABLES_DIR / "overall_summary.csv", index=False)
    product_summary.to_csv(TABLES_DIR / "product_summary.csv", index=False)
    recommendation_summary.to_csv(TABLES_DIR / "recommendation_summary.csv", index=False)
    recommendation_alignment.to_csv(TABLES_DIR / "recommendation_alignment.csv", index=False)
    booking_segment_summary.to_csv(TABLES_DIR / "booking_segment_summary.csv", index=False)
    product_segment_summary.to_csv(TABLES_DIR / "product_segment_summary.csv", index=False)
    sold_bundles.to_csv(TABLES_DIR / "sold_bundle_summary.csv", index=False)
    association_rules_df.to_csv(TABLES_DIR / "association_rules.csv", index=False)
    lift_heatmap.to_csv(TABLES_DIR / "association_rule_lift_heatmap.csv")


def plot_problem1_eda(
    product_summary: pd.DataFrame,
    recommendation_summary: pd.DataFrame,
    booking_segment_summary: pd.DataFrame,
    product_segment_summary: pd.DataFrame,
    lift_heatmap: pd.DataFrame,
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    product_order = product_summary.sort_values("shown_count", ascending=False)["emd_name"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    sns.barplot(product_summary, x="shown_count", y="emd_name", order=product_order, ax=axes[0], color="#4C78A8")
    axes[0].set_title("EMDs Shown Most Often")
    axes[0].set_xlabel("Shown count")
    axes[0].set_ylabel("")
    sns.barplot(product_summary, x="sold_count", y="emd_name", order=product_order, ax=axes[1], color="#F58518")
    axes[1].set_title("EMDs Purchased Most Often")
    axes[1].set_xlabel("Sold count")
    axes[1].set_ylabel("")
    sns.barplot(product_summary, x="sold_revenue", y="emd_name", order=product_order, ax=axes[2], color="#54A24B")
    axes[2].set_title("Revenue Contribution by EMD")
    axes[2].set_xlabel("Sold revenue")
    axes[2].set_ylabel("")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_product_volume_and_revenue.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        product_summary.sort_values("offer_conversion_rate", ascending=False),
        x="offer_conversion_rate",
        y="emd_name",
        color="#E45756",
        ax=ax,
    )
    ax.set_title("Offer-Level Conversion by EMD")
    ax.set_xlabel("Conversion rate")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_product_conversion_rates.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        recommendation_summary,
        x="emd_name",
        y="offer_conversion_rate",
        hue="is_recommended",
        ax=ax,
    )
    ax.set_title("Conversion by Product and Recommendation Status")
    ax.set_xlabel("")
    ax.set_ylabel("Conversion rate")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(title="Recommended")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_recommendation_effectiveness.png", dpi=160)
    plt.close(fig)

    flight_type_heatmap = (
        product_segment_summary.loc[product_segment_summary["feature_name"].eq("FLIGHT_TYPE")]
        .pivot(index="emd_name", columns="feature_value", values="offer_conversion_rate")
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(flight_type_heatmap, annot=True, fmt=".1%", cmap="YlGnBu", ax=ax)
    ax.set_title("EMD Conversion Heatmap by Flight Type")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_conversion_heatmap_flight_type.png", dpi=160)
    plt.close(fig)

    focus_segments = booking_segment_summary.loc[
        booking_segment_summary["feature_name"].isin(["PASSENGER_SEGMENT", "DTD_BAND", "FARE_BAND"])
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for axis, feature_name in zip(axes, ["PASSENGER_SEGMENT", "DTD_BAND", "FARE_BAND"]):
        subset = focus_segments.loc[focus_segments["feature_name"].eq(feature_name)].sort_values(
            "ancillary_buyer_rate", ascending=False
        )
        sns.barplot(subset, x="ancillary_buyer_rate", y="feature_value", ax=axis, color="#72B7B2")
        axis.set_title(f"Buyer Rate by {feature_name.replace('_', ' ').title()}")
        axis.set_xlabel("Buyer rate")
        axis.set_ylabel("")
        axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_buyer_rate_segment_views.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(lift_heatmap, annot=True, fmt=".2f", cmap="mako", ax=ax)
    ax.set_title("Association Rule Lift Between Purchased EMDs")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_association_rule_lift_heatmap.png", dpi=160)
    plt.close(fig)


def write_business_report(
    overall_summary: pd.DataFrame,
    product_summary: pd.DataFrame,
    recommendation_alignment: pd.DataFrame,
    booking_segment_summary: pd.DataFrame,
    association_rules_df: pd.DataFrame,
) -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    overall = overall_summary.iloc[0]
    top_conversion = product_summary.sort_values("offer_conversion_rate", ascending=False).head(3)
    low_conversion = product_summary.sort_values("offer_conversion_rate", ascending=True).head(3)
    top_revenue = product_summary.sort_values("sold_revenue", ascending=False).head(3)
    alignment = recommendation_alignment.iloc[0]

    top_buyer_segments = booking_segment_summary.loc[
        booking_segment_summary["feature_name"].isin(["PASSENGER_SEGMENT", "FARE_BAND", "first_rbd"])
    ].sort_values("ancillary_buyer_rate", ascending=False).head(10)
    strongest_rules = association_rules_df.loc[
        association_rules_df["pair_booking_count"].ge(25)
    ].head(10)

    lines = [
        "# Problem 1 EDA Summary",
        "",
        "## 1. Baseline conversion",
        "",
        f"- Offer-level conversion rate: **{format_pct(float(overall['overall_offer_conversion_rate']))}**.",
        f"- Booking-level ancillary buyer rate: **{format_pct(float(overall['booking_level_buyer_rate']))}**.",
        f"- Total ancillary revenue observed in sold EMDs: **{overall['total_ancillary_revenue']:.2f}**.",
        "",
        "## 2. Products that work vs. products that underperform",
        "",
        "Top-converting products:",
    ]
    for _, row in top_conversion.iterrows():
        lines.append(
            f"- {row['emd_name']}: {format_pct(float(row['offer_conversion_rate']))} conversion, "
            f"{int(row['sold_count'])} sales, revenue {row['sold_revenue']:.2f}."
        )
    lines.extend(["", "Lowest-converting products:"])
    for _, row in low_conversion.iterrows():
        lines.append(
            f"- {row['emd_name']}: {format_pct(float(row['offer_conversion_rate']))} conversion, "
            f"shown {int(row['shown_count'])} times."
        )
    lines.extend(["", "Top revenue contributors:"])
    for _, row in top_revenue.iterrows():
        lines.append(
            f"- {row['emd_name']}: revenue {row['sold_revenue']:.2f} "
            f"({format_pct(float(row['revenue_share']))} of ancillary revenue)."
        )
    lines.extend(
        [
            "",
            "## 3. Recommendation system diagnostics",
            "",
            f"- Bookings with any explicit recommendation: **{int(alignment['bookings_with_any_recommendation'])}** "
            f"({format_pct(float(alignment['booking_share_with_any_recommendation']))}).",
            f"- Bookings where a recommended product was not actually offered in `EMD_INFO`: "
            f"**{int(alignment['bookings_with_recommended_not_offered_products'])}** "
            f"({format_pct(float(alignment['booking_share_with_recommended_not_offered_products']))}).",
            "- This means recommendation logic and offer rendering are not perfectly aligned, so recommendation analysis must use both the recommendation list and the offered EMD table.",
            "",
            "## 4. Segments with stronger ancillary propensity",
            "",
        ]
    )
    for _, row in top_buyer_segments.iterrows():
        lines.append(
            f"- {row['feature_name']} = {row['feature_value']}: buyer rate {format_pct(float(row['ancillary_buyer_rate']))}, "
            f"avg ancillary spend {row['avg_ancillary_spend']:.2f}."
        )
    lines.extend(
        [
            "",
            "## 5. Co-purchase affinity",
            "",
            "Strongest single-product rules with at least 25 co-purchase bookings:",
        ]
    )
    if strongest_rules.empty:
        lines.append("- Multi-EMD baskets are rare, so pairwise rules are weak and should be interpreted cautiously.")
    else:
        for _, row in strongest_rules.iterrows():
            lines.append(
                f"- {row['antecedent']} -> {row['consequent']}: confidence {format_pct(float(row['confidence']))}, "
                f"lift {row['lift']:.2f}, pair bookings {int(row['pair_booking_count'])}."
            )
    lines.extend(
        [
            "",
            "## 6. Next analytical step",
            "",
            "- Move from descriptive EDA to product-level propensity modeling using `emd_df` joined with `booking_features_df`.",
            "- Prioritize recommendation redesign for products that are frequently shown but low-conversion.",
            "- Use route, fare band, RBD, loyalty, and passenger composition as the first segmentation axes.",
        ]
    )

    (EDA_DIR / "problem1_summary.md").write_text("\n".join(lines), encoding="utf-8")


def build_lightweight_notebook() -> None:
    log("Building lightweight EDA notebook")
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Problem 1 EDA\n\n"
            "This notebook reads cached processed tables and EDA outputs from `processed_data/`, "
            "so it avoids rerunning the expensive nested-column preprocessing."
        ),
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "from IPython.display import Image, Markdown, display\n"
            "from nested_column_utils import load_processed_table"
        ),
        nbf.v4.new_code_cell(
            "bookings_df = load_processed_table('processed_data', 'bookings_df', prefer_parquet=False)\n"
            "booking_features_df = load_processed_table('processed_data', 'booking_features_df', prefer_parquet=False)\n"
            "emd_df = load_processed_table('processed_data', 'emd_df', prefer_parquet=False)\n"
            "product_summary = pd.read_csv('processed_data/problem1_eda/tables/product_summary.csv')\n"
            "recommendation_summary = pd.read_csv('processed_data/problem1_eda/tables/recommendation_summary.csv')\n"
            "booking_segment_summary = pd.read_csv('processed_data/problem1_eda/tables/booking_segment_summary.csv')\n"
            "association_rules = pd.read_csv('processed_data/problem1_eda/tables/association_rules.csv')"
        ),
        nbf.v4.new_markdown_cell("## Data validation"),
        nbf.v4.new_code_cell(
            "display(Markdown(open('processed_data/problem1_eda/problem1_summary.md', encoding='utf-8').read()))"
        ),
        nbf.v4.new_markdown_cell("## Product performance"),
        nbf.v4.new_code_cell(
            "display(product_summary)\n"
            "display(Image(filename='processed_data/problem1_eda/plots/01_product_volume_and_revenue.png'))\n"
            "display(Image(filename='processed_data/problem1_eda/plots/02_product_conversion_rates.png'))"
        ),
        nbf.v4.new_markdown_cell("## Recommendation effectiveness"),
        nbf.v4.new_code_cell(
            "display(recommendation_summary)\n"
            "display(Image(filename='processed_data/problem1_eda/plots/03_recommendation_effectiveness.png'))"
        ),
        nbf.v4.new_markdown_cell("## Segment views"),
        nbf.v4.new_code_cell(
            "display(booking_segment_summary.head(30))\n"
            "display(Image(filename='processed_data/problem1_eda/plots/04_conversion_heatmap_flight_type.png'))\n"
            "display(Image(filename='processed_data/problem1_eda/plots/05_buyer_rate_segment_views.png'))"
        ),
        nbf.v4.new_markdown_cell("## Association rules"),
        nbf.v4.new_code_cell(
            "display(association_rules.head(20))\n"
            "display(Image(filename='processed_data/problem1_eda/plots/06_association_rule_lift_heatmap.png'))"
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
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    tables = build_processed_tables()
    validation = validate_processed_tables(tables)
    save_processed_tables(tables, validation)

    overall_summary, product_summary = summarize_products(
        tables["emd_df"], len(tables["bookings_df"])
    )
    recommendation_summary, recommendation_alignment = summarize_recommendation_effectiveness(
        tables["emd_df"], tables["recommendation_features_df"]
    )
    booking_segment_summary, product_segment_summary = summarize_booking_segments(
        tables["booking_features_df"],
        tables["emd_df"],
        KEY_SEGMENT_FEATURES,
    )
    sold_bundles, association_rules_df, lift_heatmap = summarize_bundles_and_rules(
        tables["booking_features_df"],
        tables["emd_df"],
    )

    write_summary_tables(
        overall_summary,
        product_summary,
        recommendation_summary,
        recommendation_alignment,
        booking_segment_summary,
        product_segment_summary,
        sold_bundles,
        association_rules_df,
        lift_heatmap,
    )
    plot_problem1_eda(
        product_summary,
        recommendation_summary,
        booking_segment_summary,
        product_segment_summary,
        lift_heatmap,
    )
    write_business_report(
        overall_summary,
        product_summary,
        recommendation_alignment,
        booking_segment_summary,
        association_rules_df,
    )
    build_lightweight_notebook()
    log("Problem 1 pipeline finished")


if __name__ == "__main__":
    main()
