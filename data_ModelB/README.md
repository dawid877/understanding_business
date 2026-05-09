# Model B

Goal: offer-level logistic regression for `sold` on the full booking x offered-EMD table.

Recommended starting files:
- `modelB_full_table.parquet`: full offer-level table
- `modelB_sample_table.parquet`: faster balanced sample with all positives and sampled negatives

Convenience assets:
- `modelB_sample_X_logreg_ready.npz`: ready logistic-regression matrix for the balanced sample
- `modelB_sample_y.parquet`: target aligned to the sample matrix
- `modelB_full_preprocessor.joblib`: encoder/scaler fitted on the full table

Row grain: one row per booking x offered EMD.
Use this dataset when the target is: will this booking buy this specific offered EMD?