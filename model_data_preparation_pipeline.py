from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
from joblib import dump
from scipy import sparse
from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nested_column_utils import (
    build_segment_features,
    enrich_emd_offers,
    explode_emd_info,
    explode_emd_order,
    explode_recommendations,
    explode_segments,
)

RAW_CSV = Path("understanding_business.csv")
PROCESSED_DIR = Path("processed_data")
NOTEBOOK_PATH = Path("data_preparation.ipynb")

MODEL_A_DIR = Path("data_ModelA")
MODEL_B_DIR = Path("data_ModelB")
MODEL_C_DIR = Path("data_ModelC")

ROOT_MODEL_MANIFEST = Path("model_data_manifest.json")
RANDOM_STATE = 42


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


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


def add_common_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    trip_start = pd.to_datetime(df["TRIP_START_DATE"], errors="coerce")
    sales_date = pd.to_datetime(df["SALES_DATE"], errors="coerce")

    df["trip_start_month"] = trip_start.dt.month.astype("Int64").astype("string")
    df["trip_start_dayofweek"] = trip_start.dt.day_name().astype("string")
    df["sales_month"] = sales_date.dt.month.astype("Int64").astype("string")
    df["sales_dayofweek"] = sales_date.dt.day_name().astype("string")

    df["LOYALTY_FLAG"] = np.where(
        df["LOYALTY_MEMBERSHIP_PROGRAM"].notna(),
        "Loyalty member",
        "No loyalty",
    )
    df["PASSENGER_TOTAL"] = (
        df["ADULTS"] + df["TEENAGERS"] + df["CHILDREN"] + df["INFANTS"]
    )
    df["PASSENGER_SEGMENT"] = df.apply(passenger_segment, axis=1)

    dtd_band = pd.cut(
        df["DTD"],
        bins=[-np.inf, 3, 7, 14, 30, 60, np.inf],
        labels=["0-3", "4-7", "8-14", "15-30", "31-60", "61+"],
    )
    df["DTD_BAND"] = dtd_band.astype("string").fillna("Missing DTD")

    fare_band = pd.qcut(
        df["FARE_YQ_TICKET"],
        q=5,
        duplicates="drop",
        labels=["Very low", "Low", "Medium", "High", "Very high"],
    )
    df["FARE_BAND"] = fare_band.astype("string").fillna("Missing fare")

    df["is_mixed_rbd"] = df["is_mixed_rbd"].fillna(False).astype(int)
    df["is_mixed_booking_class"] = df["is_mixed_booking_class"].fillna(False).astype(int)

    df["TRIP_START_DATE"] = trip_start
    df["SALES_DATE"] = sales_date
    return df


def ensure_base_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bookings_path = PROCESSED_DIR / "bookings_df.parquet"
    segments_path = PROCESSED_DIR / "segment_features_df.parquet"
    emd_path = PROCESSED_DIR / "emd_df.parquet"

    if bookings_path.exists() and segments_path.exists() and emd_path.exists():
        log("Loading base tables from processed_data cache")
        bookings_df = pd.read_parquet(bookings_path)
        segment_features_df = pd.read_parquet(segments_path)
        emd_df = pd.read_parquet(emd_path)
        return bookings_df, segment_features_df, emd_df

    log("Building base tables from raw CSV")
    raw_df = pd.read_csv(RAW_CSV)
    raw_df.insert(0, "booking_id", raw_df.index.astype("int64"))

    segments_df = explode_segments(raw_df[["booking_id", "segments"]])
    emd_base_df = explode_emd_info(raw_df[["booking_id", "EMD_INFO"]])
    recommendations_df = explode_recommendations(raw_df[["booking_id", "recommendations"]])
    emd_order_df = explode_emd_order(raw_df[["booking_id", "emds_order"]])
    emd_df = enrich_emd_offers(emd_base_df, recommendations_df, emd_order_df)
    segment_features_df = build_segment_features(segments_df)

    bookings_df = raw_df.drop(
        columns=["segments", "EMD_INFO", "recommendations", "emds_order"]
    ).copy()
    return bookings_df, segment_features_df, emd_df


def build_booking_feature_base(
    bookings_df: pd.DataFrame,
    segment_features_df: pd.DataFrame,
    emd_df: pd.DataFrame,
) -> pd.DataFrame:
    log("Building booking-level feature base")
    target_df = (
        emd_df.groupby("booking_id")["sold"]
        .agg(lambda s: int(s.fillna(False).any()))
        .rename("is_emd_purchased")
        .reset_index()
    )

    base = bookings_df.merge(segment_features_df, on="booking_id", how="left")
    base = add_common_engineered_features(base)
    base = base.merge(target_df, on="booking_id", how="left")
    base["is_emd_purchased"] = base["is_emd_purchased"].fillna(0).astype(int)
    return base


def build_model_a_table(booking_base_df: pd.DataFrame) -> pd.DataFrame:
    log("Creating Model A table")
    columns = [
        "booking_id",
        "is_emd_purchased",
        "OND",
        "MARKET",
        "LANGUAGE",
        "FLIGHT_TYPE",
        "DTD",
        "BROWSER_TYPE",
        "FIRST_TOUCH_CHANNEL",
        "LAST_TOUCH_CHANNEL",
        "ADULTS",
        "TEENAGERS",
        "CHILDREN",
        "INFANTS",
        "PASSENGER_TOTAL",
        "HOUR_OF_THE_DAY_PL_TIME",
        "LOGIN_STATUS",
        "FARE_YQ_TICKET",
        "segment_count",
        "first_rbd",
        "first_booking_class",
        "is_mixed_rbd",
        "is_mixed_booking_class",
        "LOYALTY_FLAG",
        "PASSENGER_SEGMENT",
        "DTD_BAND",
        "FARE_BAND",
        "trip_start_month",
        "trip_start_dayofweek",
        "sales_month",
        "sales_dayofweek",
    ]
    return booking_base_df[columns].copy()


def _add_model_b_c_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sold"] = df["sold"].fillna(False).astype(int)
    df["is_recommended"] = df["is_recommended"].fillna(False).astype(int)
    df["display_rank_among_offers"] = pd.to_numeric(
        df["display_rank_among_offers"], errors="coerce"
    )
    df["recommendation_rank"] = pd.to_numeric(df["recommendation_rank"], errors="coerce")
    df["display_rank_bucket"] = (
        df["display_rank_among_offers"].astype("Int64").astype("string").fillna("Missing")
    )
    df["recommendation_rank_bucket"] = (
        df["recommendation_rank"].astype("Int64").astype("string").fillna("Not recommended")
    )
    return df


def build_model_b_table(
    booking_base_df: pd.DataFrame,
    emd_df: pd.DataFrame,
) -> pd.DataFrame:
    log("Creating Model B table")
    join_columns = [
        "booking_id",
        "OND",
        "MARKET",
        "LANGUAGE",
        "FLIGHT_TYPE",
        "DTD",
        "BROWSER_TYPE",
        "FIRST_TOUCH_CHANNEL",
        "LAST_TOUCH_CHANNEL",
        "ADULTS",
        "TEENAGERS",
        "CHILDREN",
        "INFANTS",
        "PASSENGER_TOTAL",
        "HOUR_OF_THE_DAY_PL_TIME",
        "LOGIN_STATUS",
        "FARE_YQ_TICKET",
        "segment_count",
        "first_rbd",
        "first_booking_class",
        "is_mixed_rbd",
        "is_mixed_booking_class",
        "LOYALTY_FLAG",
        "PASSENGER_SEGMENT",
        "DTD_BAND",
        "FARE_BAND",
        "trip_start_month",
        "trip_start_dayofweek",
        "sales_month",
        "sales_dayofweek",
    ]
    model_b = emd_df.merge(booking_base_df[join_columns], on="booking_id", how="left")
    model_b = _add_model_b_c_features(model_b)
    model_b.insert(0, "model_b_row_id", np.arange(len(model_b), dtype=np.int64))
    columns = [
        "model_b_row_id",
        "booking_id",
        "sold",
        "emd_name",
        "emd_price",
        "is_recommended",
        "display_rank_among_offers",
        "display_rank_bucket",
        "recommendation_rank",
        "recommendation_rank_bucket",
    ] + [col for col in join_columns if col != "booking_id"]
    return model_b[columns].copy()


def build_model_b_balanced_sample(
    model_b_df: pd.DataFrame,
    negative_multiplier: int = 3,
) -> pd.DataFrame:
    log("Creating Model B balanced sample")
    positives = model_b_df.loc[model_b_df["sold"].eq(1)].copy()
    negatives = model_b_df.loc[model_b_df["sold"].eq(0)].copy()

    sampled_negative_groups = []
    for emd_name, positive_group in positives.groupby("emd_name"):
        negative_group = negatives.loc[negatives["emd_name"].eq(emd_name)]
        sample_size = min(len(negative_group), negative_multiplier * len(positive_group))
        sampled_negative_groups.append(
            negative_group.sample(
                n=sample_size,
                random_state=RANDOM_STATE,
                replace=False,
            )
        )
    sampled_negatives = pd.concat(sampled_negative_groups, ignore_index=True)
    sampled = (
        pd.concat([positives, sampled_negatives], ignore_index=True)
        .sort_values("model_b_row_id")
        .reset_index(drop=True)
    )
    return sampled


def build_model_c_table(model_b_df: pd.DataFrame) -> pd.DataFrame:
    log("Creating Model C table")
    buyer_booking_ids = model_b_df.groupby("booking_id")["sold"].max()
    buyer_booking_ids = buyer_booking_ids.loc[buyer_booking_ids.eq(1)].index
    model_c = model_b_df.loc[model_b_df["booking_id"].isin(buyer_booking_ids)].copy()
    model_c.insert(0, "model_c_row_id", np.arange(len(model_c), dtype=np.int64))
    return model_c


def build_logreg_preprocessor(
    categorical_cols: list[str],
    numeric_cols: list[str],
    min_frequency: int,
) -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=True,
                ),
            )
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_cols),
            ("numeric", numeric_pipeline, numeric_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def save_sparse_matrix(matrix: sparse.spmatrix, output_path: Path) -> None:
    if not sparse.issparse(matrix):
        matrix = sparse.csr_matrix(matrix)
    matrix = matrix.tocsr().astype(np.float32)
    save_npz(output_path, matrix)


def write_feature_names(preprocessor: ColumnTransformer, output_path: Path) -> list[str]:
    feature_names = preprocessor.get_feature_names_out().tolist()
    output_path.write_text("\n".join(feature_names), encoding="utf-8")
    return feature_names


def package_model_dataset(
    df: pd.DataFrame,
    output_dir: Path,
    dataset_name: str,
    id_cols: list[str],
    target_col: str,
    categorical_cols: list[str],
    numeric_cols: list[str],
    min_frequency: int,
    save_encoded_matrix: bool,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_table_path = output_dir / f"{dataset_name}_table.parquet"
    df.to_parquet(raw_table_path, index=False)

    ids_df = df[id_cols].copy()
    y_df = df[id_cols + [target_col]].copy()
    ids_path = output_dir / f"{dataset_name}_ids.parquet"
    y_path = output_dir / f"{dataset_name}_y.parquet"
    ids_df.to_parquet(ids_path, index=False)
    y_df.to_parquet(y_path, index=False)

    X_df = df[categorical_cols + numeric_cols].copy()
    for col in categorical_cols:
        X_df[col] = X_df[col].astype("string").fillna("Missing").astype("category")
    for col in numeric_cols:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce").astype("float32")

    preprocessor = build_logreg_preprocessor(
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
        min_frequency=min_frequency,
    )
    preprocessor.fit(X_df)

    preprocessor_path = output_dir / f"{dataset_name}_preprocessor.joblib"
    dump(preprocessor, preprocessor_path)

    feature_names_path = output_dir / f"{dataset_name}_feature_names.txt"
    feature_names = write_feature_names(preprocessor, feature_names_path)

    matrix_path = None
    if save_encoded_matrix:
        transformed = preprocessor.transform(X_df)
        matrix_path = output_dir / f"{dataset_name}_X_logreg_ready.npz"
        save_sparse_matrix(transformed, matrix_path)

    manifest = {
        "dataset_name": dataset_name,
        "rows": int(len(df)),
        "id_columns": id_cols,
        "target_column": target_col,
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "raw_table_path": str(raw_table_path),
        "ids_path": str(ids_path),
        "target_path": str(y_path),
        "preprocessor_path": str(preprocessor_path),
        "feature_names_path": str(feature_names_path),
        "matrix_path": str(matrix_path) if matrix_path else None,
        "encoded_feature_count": len(feature_names),
        "min_frequency_for_infrequent_categories": min_frequency,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / f"{dataset_name}_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def write_readme(output_dir: Path, content: str) -> None:
    (output_dir / "README.md").write_text(content, encoding="utf-8")


def build_readmes(manifests: dict[str, dict[str, object]]) -> None:
    write_readme(
        MODEL_A_DIR,
        "\n".join(
            [
                "# Model A",
                "",
                "Goal: booking-level logistic regression for `is_emd_purchased`.",
                "",
                "Recommended starting file:",
                f"- `{Path(manifests['modelA']['raw_table_path']).name}`",
                "",
                "Convenience assets:",
                f"- `{Path(manifests['modelA']['matrix_path']).name}`: ready logistic-regression feature matrix",
                f"- `{Path(manifests['modelA']['target_path']).name}`: target aligned to the matrix",
                f"- `{Path(manifests['modelA']['preprocessor_path']).name}`: saved encoder/scaler",
                "",
                "Row grain: one row per booking.",
                "Use this dataset when the target is: did the booking buy any EMD at all?",
            ]
        ),
    )

    write_readme(
        MODEL_B_DIR,
        "\n".join(
            [
                "# Model B",
                "",
                "Goal: offer-level logistic regression for `sold` on the full booking x offered-EMD table.",
                "",
                "Recommended starting files:",
                f"- `{Path(manifests['modelB_full']['raw_table_path']).name}`: full offer-level table",
                f"- `{Path(manifests['modelB_sample']['raw_table_path']).name}`: faster balanced sample with all positives and sampled negatives",
                "",
                "Convenience assets:",
                f"- `{Path(manifests['modelB_sample']['matrix_path']).name}`: ready logistic-regression matrix for the balanced sample",
                f"- `{Path(manifests['modelB_sample']['target_path']).name}`: target aligned to the sample matrix",
                f"- `{Path(manifests['modelB_full']['preprocessor_path']).name}`: encoder/scaler fitted on the full table",
                "",
                "Row grain: one row per booking x offered EMD.",
                "Use this dataset when the target is: will this booking buy this specific offered EMD?",
            ]
        ),
    )

    write_readme(
        MODEL_C_DIR,
        "\n".join(
            [
                "# Model C",
                "",
                "Goal: buyer-only offer-level logistic regression for `sold` within bookings that bought at least one EMD.",
                "",
                "Recommended starting file:",
                f"- `{Path(manifests['modelC']['raw_table_path']).name}`",
                "",
                "Convenience assets:",
                f"- `{Path(manifests['modelC']['matrix_path']).name}`: ready logistic-regression feature matrix",
                f"- `{Path(manifests['modelC']['target_path']).name}`: target aligned to the matrix",
                f"- `{Path(manifests['modelC']['preprocessor_path']).name}`: saved encoder/scaler",
                "",
                "Row grain: one row per booking x offered EMD, restricted to buyer bookings only.",
                "Use this dataset when the target is: among buyer bookings, which offered EMD gets chosen?",
            ]
        ),
    )


def build_notebook() -> None:
    log("Building data preparation notebook")
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Data Preparation\n\n"
            "This notebook documents the preparation workflow for the three modeling datasets:\n"
            "- Model A: booking-level `is_emd_purchased`\n"
            "- Model B: full offer-level `sold`\n"
            "- Model C: buyer-only offer-level `sold`\n\n"
            "The raw CSV contains nested JSON-style columns (`segments`, `EMD_INFO`, `recommendations`, `emds_order`), so the first step is to flatten them."
        ),
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "from nested_column_utils import (\n"
            "    explode_segments,\n"
            "    explode_emd_info,\n"
            "    explode_recommendations,\n"
            "    explode_emd_order,\n"
            "    enrich_emd_offers,\n"
            "    build_segment_features,\n"
            ")\n"
            "from model_data_preparation_pipeline import (\n"
            "    ensure_base_tables,\n"
            "    build_booking_feature_base,\n"
            "    build_model_a_table,\n"
            "    build_model_b_table,\n"
            "    build_model_b_balanced_sample,\n"
            "    build_model_c_table,\n"
            ")\n"
            "from IPython.display import display, Markdown"
        ),
        nbf.v4.new_markdown_cell("## 1. Load or rebuild the flattened base tables"),
        nbf.v4.new_code_cell(
            "bookings_df, segment_features_df, emd_df = ensure_base_tables()\n"
            "display(bookings_df.head())\n"
            "display(segment_features_df.head())\n"
            "display(emd_df.head())"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. What happened to the nested JSON columns?\n\n"
            "- `segments` was exploded into detailed segment rows and summarized into booking-level segment features.\n"
            "- `EMD_INFO` was exploded into one row per offered EMD with `emd_price` and `sold`.\n"
            "- `recommendations` became an `is_recommended` signal.\n"
            "- `emds_order` became display-rank features."
        ),
        nbf.v4.new_markdown_cell("## 3. Build common booking-level engineered features"),
        nbf.v4.new_code_cell(
            "booking_base_df = build_booking_feature_base(bookings_df, segment_features_df, emd_df)\n"
            "display(booking_base_df.head())"
        ),
        nbf.v4.new_markdown_cell("## 4. Create the three modeling tables"),
        nbf.v4.new_code_cell(
            "model_a_df = build_model_a_table(booking_base_df)\n"
            "model_b_df = build_model_b_table(booking_base_df, emd_df)\n"
            "model_b_sample_df = build_model_b_balanced_sample(model_b_df)\n"
            "model_c_df = build_model_c_table(model_b_df)\n"
            "display(Markdown(f'Model A rows: **{len(model_a_df):,}**'))\n"
            "display(Markdown(f'Model B rows: **{len(model_b_df):,}**'))\n"
            "display(Markdown(f'Model B balanced sample rows: **{len(model_b_sample_df):,}**'))\n"
            "display(Markdown(f'Model C rows: **{len(model_c_df):,}**'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Logistic-regression readiness\n\n"
            "Each model folder contains:\n"
            "- a curated raw modeling table\n"
            "- the target file\n"
            "- a saved scikit-learn encoder/scaler (`preprocessor.joblib`)\n"
            "- encoded feature names\n"
            "- and, where practical, a ready sparse matrix for logistic regression"
        ),
        nbf.v4.new_code_cell(
            "display(Markdown(open('data_ModelA/README.md', encoding='utf-8').read()))\n"
            "display(Markdown(open('data_ModelB/README.md', encoding='utf-8').read()))\n"
            "display(Markdown(open('data_ModelC/README.md', encoding='utf-8').read()))"
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Final note\n\n"
            "We did **not** use a single universal `booking x segment x EMD` table as the main modeling base, because that would duplicate bookings across segments and is not ideal for the three different targets. Instead, each model gets the row grain that best matches its prediction task."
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
    bookings_df, segment_features_df, emd_df = ensure_base_tables()
    booking_base_df = build_booking_feature_base(bookings_df, segment_features_df, emd_df)

    model_a_df = build_model_a_table(booking_base_df)
    model_b_df = build_model_b_table(booking_base_df, emd_df)
    model_b_sample_df = build_model_b_balanced_sample(model_b_df)
    model_c_df = build_model_c_table(model_b_df)

    model_a_categorical = [
        "OND",
        "MARKET",
        "LANGUAGE",
        "FLIGHT_TYPE",
        "BROWSER_TYPE",
        "FIRST_TOUCH_CHANNEL",
        "LAST_TOUCH_CHANNEL",
        "LOGIN_STATUS",
        "LOYALTY_FLAG",
        "PASSENGER_SEGMENT",
        "DTD_BAND",
        "FARE_BAND",
        "first_rbd",
        "first_booking_class",
        "trip_start_month",
        "trip_start_dayofweek",
        "sales_month",
        "sales_dayofweek",
    ]
    model_a_numeric = [
        "ADULTS",
        "TEENAGERS",
        "CHILDREN",
        "INFANTS",
        "PASSENGER_TOTAL",
        "DTD",
        "HOUR_OF_THE_DAY_PL_TIME",
        "FARE_YQ_TICKET",
        "segment_count",
        "is_mixed_rbd",
        "is_mixed_booking_class",
    ]

    model_b_categorical = [
        "emd_name",
        "OND",
        "MARKET",
        "LANGUAGE",
        "FLIGHT_TYPE",
        "BROWSER_TYPE",
        "FIRST_TOUCH_CHANNEL",
        "LAST_TOUCH_CHANNEL",
        "LOGIN_STATUS",
        "LOYALTY_FLAG",
        "PASSENGER_SEGMENT",
        "DTD_BAND",
        "FARE_BAND",
        "first_rbd",
        "first_booking_class",
        "trip_start_month",
        "trip_start_dayofweek",
        "sales_month",
        "sales_dayofweek",
        "display_rank_bucket",
        "recommendation_rank_bucket",
    ]
    model_b_numeric = [
        "ADULTS",
        "TEENAGERS",
        "CHILDREN",
        "INFANTS",
        "PASSENGER_TOTAL",
        "DTD",
        "HOUR_OF_THE_DAY_PL_TIME",
        "FARE_YQ_TICKET",
        "segment_count",
        "is_mixed_rbd",
        "is_mixed_booking_class",
        "emd_price",
        "is_recommended",
        "display_rank_among_offers",
        "recommendation_rank",
    ]

    log("Packaging Model A dataset")
    model_a_manifest = package_model_dataset(
        df=model_a_df,
        output_dir=MODEL_A_DIR,
        dataset_name="modelA",
        id_cols=["booking_id"],
        target_col="is_emd_purchased",
        categorical_cols=model_a_categorical,
        numeric_cols=model_a_numeric,
        min_frequency=50,
        save_encoded_matrix=True,
    )

    log("Packaging Model B datasets")
    model_b_full_manifest = package_model_dataset(
        df=model_b_df,
        output_dir=MODEL_B_DIR,
        dataset_name="modelB_full",
        id_cols=["model_b_row_id", "booking_id"],
        target_col="sold",
        categorical_cols=model_b_categorical,
        numeric_cols=model_b_numeric,
        min_frequency=100,
        save_encoded_matrix=False,
    )
    model_b_sample_manifest = package_model_dataset(
        df=model_b_sample_df,
        output_dir=MODEL_B_DIR,
        dataset_name="modelB_sample",
        id_cols=["model_b_row_id", "booking_id"],
        target_col="sold",
        categorical_cols=model_b_categorical,
        numeric_cols=model_b_numeric,
        min_frequency=100,
        save_encoded_matrix=True,
    )

    log("Packaging Model C dataset")
    model_c_manifest = package_model_dataset(
        df=model_c_df,
        output_dir=MODEL_C_DIR,
        dataset_name="modelC",
        id_cols=["model_c_row_id", "model_b_row_id", "booking_id"],
        target_col="sold",
        categorical_cols=model_b_categorical,
        numeric_cols=model_b_numeric,
        min_frequency=50,
        save_encoded_matrix=True,
    )

    manifests = {
        "modelA": model_a_manifest,
        "modelB_full": model_b_full_manifest,
        "modelB_sample": model_b_sample_manifest,
        "modelC": model_c_manifest,
    }
    build_readmes(manifests)
    build_notebook()

    ROOT_MODEL_MANIFEST.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "manifests": manifests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log("Model data preparation pipeline finished")


if __name__ == "__main__":
    main()
