# Problem 1 EDA Summary

## 1. Baseline conversion

- Offer-level conversion rate: **2.22%**.
- Booking-level ancillary buyer rate: **8.34%**.
- Total ancillary revenue observed in sold EMDs: **577642.41**.

## 2. Products that work vs. products that underperform

Top-converting products:
- BAGGAGE: 5.25% conversion, 26292 sales, revenue 392588.02.
- FAST TRACK: 2.46% conversion, 8019 sales, revenue 19548.78.
- PET: 1.16% conversion, 4351 sales, revenue 94554.58.

Lowest-converting products:
- BUSINESS LOUNGE: 0.47% conversion, shown 171476 times.
- SPECIAL EQUIPMENT: 0.64% conversion, shown 298377 times.
- MEAL: 1.13% conversion, shown 390162 times.

Top revenue contributors:
- BAGGAGE: revenue 392588.02 (67.96% of ancillary revenue).
- PET: revenue 94554.58 (16.37% of ancillary revenue).
- SPECIAL EQUIPMENT: revenue 43444.69 (7.52% of ancillary revenue).

## 3. Recommendation system diagnostics

- Bookings with any explicit recommendation: **175395** (33.22%).
- Bookings where a recommended product was not actually offered in `EMD_INFO`: **47816** (9.06%).
- This means recommendation logic and offer rendering are not perfectly aligned, so recommendation analysis must use both the recommendation list and the offered EMD table.

## 4. Segments with stronger ancillary propensity

- PASSENGER_SEGMENT = Family / group with children: buyer rate 23.60%, avg ancillary spend 4.35.
- PASSENGER_SEGMENT = Single adult with children: buyer rate 15.90%, avg ancillary spend 1.96.
- PASSENGER_SEGMENT = Adult group: buyer rate 14.44%, avg ancillary spend 3.02.
- PASSENGER_SEGMENT = Adults with teenagers: buyer rate 14.31%, avg ancillary spend 2.23.
- FARE_BAND = Very high: buyer rate 13.28%, avg ancillary spend 2.70.
- first_rbd = J: buyer rate 13.14%, avg ancillary spend 2.06.
- PASSENGER_SEGMENT = Two adults: buyer rate 11.78%, avg ancillary spend 1.64.
- first_rbd = N: buyer rate 11.43%, avg ancillary spend 0.73.
- first_rbd = Y: buyer rate 11.22%, avg ancillary spend 1.70.
- first_rbd = I: buyer rate 10.37%, avg ancillary spend 0.85.

## 5. Co-purchase affinity

Strongest single-product rules with at least 25 co-purchase bookings:
- BUSINESS LOUNGE -> FAST TRACK: confidence 8.36%, lift 5.51, pair bookings 67.
- FAST TRACK -> BUSINESS LOUNGE: confidence 0.84%, lift 5.51, pair bookings 67.
- BUSINESS LOUNGE -> MEAL: confidence 3.87%, lift 4.65, pair bookings 31.
- MEAL -> BUSINESS LOUNGE: confidence 0.71%, lift 4.65, pair bookings 31.
- FAST TRACK -> MEAL: confidence 3.18%, lift 3.82, pair bookings 255.
- MEAL -> FAST TRACK: confidence 5.80%, lift 3.82, pair bookings 255.
- BAGGAGE -> SPECIAL EQUIPMENT: confidence 0.87%, lift 2.41, pair bookings 230.
- SPECIAL EQUIPMENT -> BAGGAGE: confidence 11.99%, lift 2.41, pair bookings 230.
- BAGGAGE -> PET: confidence 1.48%, lift 1.80, pair bookings 389.
- PET -> BAGGAGE: confidence 8.94%, lift 1.80, pair bookings 389.

## 6. Next analytical step

- Move from descriptive EDA to product-level propensity modeling using `emd_df` joined with `booking_features_df`.
- Prioritize recommendation redesign for products that are frequently shown but low-conversion.
- Use route, fare band, RBD, loyalty, and passenger composition as the first segmentation axes.