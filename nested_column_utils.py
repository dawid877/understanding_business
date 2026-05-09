from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

SEGMENT_KEYS = [
    "ORIGIN_AIRPORT_CODE",
    "DESTINATION_AIRPORT_CODE",
    "DEPARTURE_DATE",
    "DEPARTURE_DATE_UTC",
    "ARRIVAL_DATE",
    "ARRIVAL_DATE_UTC",
    "BOOKING_CLASS",
    "RBD",
]

EMD_KEYS = ["emd_name", "emd_price", "sold"]

EMD_PRODUCTS = [
    "BAGGAGE",
    "BUSINESS LOUNGE",
    "FAST TRACK",
    "MEAL",
    "PET",
    "SPECIAL EQUIPMENT",
]


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def save_processed_table(
    df: pd.DataFrame,
    output_dir: str | Path,
    table_name: str,
    parquet: bool = True,
) -> dict[str, object]:
    """Save one processed table to CSV and, when available, Parquet."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / f"{table_name}.csv"
    df.to_csv(csv_path, index=False)

    metadata: dict[str, object] = {
        "table_name": table_name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "csv_path": str(csv_path),
        "parquet_path": None,
    }

    if parquet:
        parquet_path = output_path / f"{table_name}.parquet"
        try:
            df.to_parquet(parquet_path, index=False)
            metadata["parquet_path"] = str(parquet_path)
        except Exception:
            metadata["parquet_path"] = None

    return metadata


def load_processed_table(
    output_dir: str | Path,
    table_name: str,
    prefer_parquet: bool = True,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """Load a saved processed table, preferring Parquet when it exists."""
    output_path = Path(output_dir)
    parquet_path = output_path / f"{table_name}.parquet"
    csv_path = output_path / f"{table_name}.csv"

    if prefer_parquet and parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return pd.read_csv(csv_path, **read_csv_kwargs)


def _explode_string_list(
    bookings: pd.DataFrame,
    source_col: str,
    value_col: str,
    index_col: str,
    id_col: str = "booking_id",
    drop_blank: bool = True,
) -> pd.DataFrame:
    """Explode a JSON list stored as a string into one row per item."""
    nested = bookings[[id_col, source_col]].copy()
    nested[source_col] = nested[source_col].map(json.loads)
    exploded = nested.explode(source_col, ignore_index=True)
    exploded[value_col] = exploded[source_col].fillna("").astype(str)
    if drop_blank:
        exploded = exploded.loc[exploded[value_col].ne("")].copy()
    exploded[index_col] = exploded.groupby(id_col).cumcount()
    return exploded[[id_col, index_col, value_col]].reset_index(drop=True)


def read_bookings_for_nested_eda(
    csv_path: str | Path,
    extra_columns: Iterable[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read only the columns needed for nested-column EDA."""
    requested = ["segments", "EMD_INFO", "recommendations", "emds_order"]
    if extra_columns:
        requested.extend(extra_columns)
    usecols = list(dict.fromkeys(requested))
    df = pd.read_csv(csv_path, usecols=usecols, nrows=nrows)
    return df.reset_index().rename(columns={"index": "booking_id"})


def explode_segments(
    bookings: pd.DataFrame,
    id_col: str = "booking_id",
    source_col: str = "segments",
) -> pd.DataFrame:
    """Convert the stringified segments array into one row per segment."""
    nested = bookings[[id_col, source_col]].copy()
    nested[source_col] = nested[source_col].map(json.loads)
    exploded = nested.explode(source_col, ignore_index=True)
    payload = pd.json_normalize(exploded[source_col]).reindex(columns=SEGMENT_KEYS)
    segments = pd.concat([exploded[[id_col]].reset_index(drop=True), payload], axis=1)
    segments.insert(1, "segment_index", segments.groupby(id_col).cumcount())
    for col in [
        "DEPARTURE_DATE",
        "DEPARTURE_DATE_UTC",
        "ARRIVAL_DATE",
        "ARRIVAL_DATE_UTC",
    ]:
        segments[col] = pd.to_datetime(segments[col], utc=True, errors="coerce")
    return segments


def explode_emd_info(
    bookings: pd.DataFrame,
    id_col: str = "booking_id",
    source_col: str = "EMD_INFO",
) -> pd.DataFrame:
    """Convert the stringified EMD array into one row per shown product."""
    nested = bookings[[id_col, source_col]].copy()
    nested[source_col] = nested[source_col].map(json.loads)
    exploded = nested.explode(source_col, ignore_index=True)
    payload = pd.json_normalize(exploded[source_col]).reindex(columns=EMD_KEYS)
    emds = pd.concat([exploded[[id_col]].reset_index(drop=True), payload], axis=1)
    emds.insert(1, "emd_index", emds.groupby(id_col).cumcount())
    emds["emd_price"] = pd.to_numeric(emds["emd_price"], errors="coerce")
    emds["sold"] = (
        emds["sold"].astype(str).str.lower().map({"true": True, "false": False}).astype("boolean")
    )
    return emds


def explode_recommendations(
    bookings: pd.DataFrame,
    id_col: str = "booking_id",
    source_col: str = "recommendations",
) -> pd.DataFrame:
    """Convert the stringified recommendations list into one row per recommended product."""
    return _explode_string_list(
        bookings,
        source_col=source_col,
        value_col="recommended_emd_name",
        index_col="recommendation_index",
        id_col=id_col,
        drop_blank=True,
    )


def explode_emd_order(
    bookings: pd.DataFrame,
    id_col: str = "booking_id",
    source_col: str = "emds_order",
) -> pd.DataFrame:
    """Convert the stringified EMD order list into one row per ordered slot."""
    return _explode_string_list(
        bookings,
        source_col=source_col,
        value_col="ordered_emd_name",
        index_col="emd_order_index",
        id_col=id_col,
        drop_blank=True,
    )


def enrich_emd_offers(
    emds: pd.DataFrame,
    recommendations: pd.DataFrame | None = None,
    emd_order: pd.DataFrame | None = None,
    id_col: str = "booking_id",
) -> pd.DataFrame:
    """Attach recommendation and display-order context to offered EMD rows."""
    enriched = emds.copy()

    if recommendations is not None and not recommendations.empty:
        recs = recommendations.rename(
            columns={"recommended_emd_name": "emd_name"}
        )[[id_col, "emd_name", "recommendation_index"]].copy()
        recs["is_recommended"] = True
        enriched = enriched.merge(recs, on=[id_col, "emd_name"], how="left")
        enriched["is_recommended"] = enriched["is_recommended"].fillna(False)
    else:
        enriched["recommendation_index"] = pd.NA
        enriched["is_recommended"] = False

    if emd_order is not None and not emd_order.empty:
        order_df = emd_order.rename(columns={"ordered_emd_name": "emd_name"})[
            [id_col, "emd_name", "emd_order_index"]
        ].copy()
        enriched = enriched.merge(order_df, on=[id_col, "emd_name"], how="left")
        enriched["display_rank"] = enriched["emd_order_index"] + 1
        enriched["display_rank_among_offers"] = (
            enriched.groupby(id_col)["emd_order_index"].rank(method="first").astype("Int64")
        )
    else:
        enriched["emd_order_index"] = pd.NA
        enriched["display_rank"] = pd.NA
        enriched["display_rank_among_offers"] = pd.NA

    enriched["recommendation_rank"] = (
        pd.to_numeric(enriched.get("recommendation_index"), errors="coerce") + 1
    ).astype("Int64")
    enriched["display_rank"] = pd.to_numeric(
        enriched["display_rank"], errors="coerce"
    ).astype("Int64")
    enriched["display_rank_among_offers"] = pd.to_numeric(
        enriched["display_rank_among_offers"], errors="coerce"
    ).astype("Int64")
    enriched["is_recommended"] = enriched["is_recommended"].astype("boolean")
    return enriched


def build_segment_features(
    segments: pd.DataFrame,
    id_col: str = "booking_id",
) -> pd.DataFrame:
    """Create booking-level itinerary features from the long segments table."""
    ordered = segments.sort_values([id_col, "segment_index"]).copy()
    ordered["leg"] = (
        ordered["ORIGIN_AIRPORT_CODE"].fillna("")
        + "-"
        + ordered["DESTINATION_AIRPORT_CODE"].fillna("")
    )
    group = ordered.groupby(id_col, sort=False)

    features = group.agg(
        segment_count=("segment_index", "count"),
        first_origin_airport=("ORIGIN_AIRPORT_CODE", "first"),
        final_destination_airport=("DESTINATION_AIRPORT_CODE", "last"),
        first_departure_local=("DEPARTURE_DATE", "first"),
        last_arrival_local=("ARRIVAL_DATE", "last"),
        first_departure_utc=("DEPARTURE_DATE_UTC", "first"),
        last_arrival_utc=("ARRIVAL_DATE_UTC", "last"),
        first_rbd=("RBD", "first"),
        last_rbd=("RBD", "last"),
        first_booking_class=("BOOKING_CLASS", "first"),
        last_booking_class=("BOOKING_CLASS", "last"),
    )

    features["journey_path"] = group["leg"].agg("|".join)
    features["rbd_sequence"] = group["RBD"].agg(
        lambda s: "|".join(s.fillna("NA").astype(str))
    )
    features["booking_class_sequence"] = group["BOOKING_CLASS"].agg(
        lambda s: "|".join(s.fillna("NA").astype(str))
    )
    features["is_mixed_rbd"] = group["RBD"].nunique(dropna=False).gt(1)
    features["is_mixed_booking_class"] = group["BOOKING_CLASS"].nunique(dropna=False).gt(1)

    return features.reset_index()


def build_recommendation_features(
    emds: pd.DataFrame,
    recommendations: pd.DataFrame,
    emd_order: pd.DataFrame,
    id_col: str = "booking_id",
) -> pd.DataFrame:
    """Create booking-level recommendation diagnostics."""
    offered = emds.groupby(id_col)["emd_name"].agg(list).rename("offered_products")
    recommended = recommendations.groupby(id_col)["recommended_emd_name"].agg(list).rename(
        "recommended_products"
    )
    ordered = emd_order.groupby(id_col)["ordered_emd_name"].agg(list).rename("ordered_products")

    features = pd.concat([offered, recommended, ordered], axis=1).reset_index()
    for col in ["offered_products", "recommended_products", "ordered_products"]:
        features[col] = features[col].apply(lambda x: x if isinstance(x, list) else [])

    features["offered_product_count"] = features["offered_products"].map(len)
    features["recommended_product_count"] = features["recommended_products"].map(len)
    features["ordered_product_count"] = features["ordered_products"].map(len)
    features["recommended_products_joined"] = features["recommended_products"].map("|".join)
    features["ordered_products_joined"] = features["ordered_products"].map("|".join)
    features["recommended_offered_overlap_count"] = [
        len(set(offered_products) & set(recommended_products))
        for offered_products, recommended_products in zip(
            features["offered_products"], features["recommended_products"]
        )
    ]
    features["recommended_not_offered_count"] = [
        len(set(recommended_products) - set(offered_products))
        for offered_products, recommended_products in zip(
            features["offered_products"], features["recommended_products"]
        )
    ]
    features["has_any_recommendation"] = features["recommended_product_count"].gt(0)

    return features.drop(columns=["offered_products", "recommended_products", "ordered_products"])


def build_basket_features(
    emds: pd.DataFrame,
    id_col: str = "booking_id",
) -> pd.DataFrame:
    """Create booking-level ancillary basket features from the long EMD table."""
    ordered = emds.sort_values([id_col, "emd_index"]).copy()
    sold_only = ordered.loc[ordered["sold"].fillna(False)].copy()

    features = ordered.groupby(id_col).agg(
        emd_offer_count=("emd_name", "count"),
        shown_products=("emd_name", lambda s: "|".join(s.astype(str))),
        total_offered_emd_revenue=("emd_price", "sum"),
        average_offered_emd_price=("emd_price", "mean"),
        sold_emd_count=("sold", lambda s: int(s.fillna(False).sum())),
        any_emd_sold=("sold", lambda s: bool(s.fillna(False).any())),
    )
    if "is_recommended" in ordered.columns:
        features["shown_recommended_count"] = ordered.groupby(id_col)["is_recommended"].agg(
            lambda s: int(s.fillna(False).sum())
        )

    sold_summary = sold_only.groupby(id_col).agg(
        sold_products=("emd_name", lambda s: "|".join(s.astype(str))),
        sold_emd_revenue=("emd_price", "sum"),
        average_sold_emd_price=("emd_price", "mean"),
    )

    basket = features.join(sold_summary, how="left").reset_index()
    basket["sold_products"] = basket["sold_products"].fillna("")
    basket["sold_emd_revenue"] = basket["sold_emd_revenue"].fillna(0.0)
    return basket


def build_emd_wide_features(
    emds: pd.DataFrame,
    id_col: str = "booking_id",
) -> pd.DataFrame:
    """Pivot EMD offers into one booking row with product-specific columns."""
    ordered = emds.sort_values([id_col, "emd_index"]).copy()
    shown = ordered.assign(shown=True)

    price = ordered.pivot(index=id_col, columns="emd_name", values="emd_price")
    sold = ordered.pivot(index=id_col, columns="emd_name", values="sold")
    shown_flag = shown.pivot(index=id_col, columns="emd_name", values="shown")

    price = price.reindex(columns=EMD_PRODUCTS)
    sold = sold.reindex(columns=EMD_PRODUCTS)
    shown_flag = shown_flag.reindex(columns=EMD_PRODUCTS)

    price.columns = [f"emd_price__{_slugify(col)}" for col in price.columns]
    sold.columns = [f"emd_sold__{_slugify(col)}" for col in sold.columns]
    shown_flag.columns = [f"emd_shown__{_slugify(col)}" for col in shown_flag.columns]

    booking_features = ordered.groupby(id_col).agg(
        emd_offer_count=("emd_name", "count"),
        emd_products_shown=("emd_name", lambda s: "|".join(s.astype(str))),
        emd_products_sold=(
            "emd_name",
            lambda s: "|".join(
                ordered.loc[s.index]
                .loc[ordered.loc[s.index, "sold"].fillna(False), "emd_name"]
                .astype(str)
            ),
        ),
        sold_emd_count=("sold", lambda s: int(s.fillna(False).sum())),
        any_emd_sold=("sold", lambda s: bool(s.fillna(False).any())),
    )

    return (
        pd.concat([booking_features, price, sold, shown_flag], axis=1)
        .reset_index()
        .sort_values(id_col)
        .reset_index(drop=True)
    )


def prepare_nested_eda_tables(
    csv_path: str | Path,
    extra_columns: Iterable[str] | None = None,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Return the main split tables for EDA.

    Returns:
        bookings, segments_long, emd_long, segment_features, emd_wide
    """
    bookings = read_bookings_for_nested_eda(csv_path, extra_columns=extra_columns, nrows=nrows)
    segments_long = explode_segments(bookings)
    emd_long = explode_emd_info(bookings)
    segment_features = build_segment_features(segments_long)
    emd_wide = build_emd_wide_features(emd_long)
    return bookings, segments_long, emd_long, segment_features, emd_wide
