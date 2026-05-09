# Model A

Goal: booking-level logistic regression for `is_emd_purchased`.

Recommended starting file:
- `modelA_table.parquet`

Convenience assets:
- `modelA_X_logreg_ready.npz`: ready logistic-regression feature matrix
- `modelA_y.parquet`: target aligned to the matrix
- `modelA_preprocessor.joblib`: saved encoder/scaler

Row grain: one row per booking.
Use this dataset when the target is: did the booking buy any EMD at all?