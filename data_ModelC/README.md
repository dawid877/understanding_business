# Model C

Goal: buyer-only offer-level logistic regression for `sold` within bookings that bought at least one EMD.

Recommended starting file:
- `modelC_table.parquet`

Convenience assets:
- `modelC_X_logreg_ready.npz`: ready logistic-regression feature matrix
- `modelC_y.parquet`: target aligned to the matrix
- `modelC_preprocessor.joblib`: saved encoder/scaler

Row grain: one row per booking x offered EMD, restricted to buyer bookings only.
Use this dataset when the target is: among buyer bookings, which offered EMD gets chosen?