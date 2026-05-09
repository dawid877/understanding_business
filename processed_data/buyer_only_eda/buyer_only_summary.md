# Buyer-Only EDA Summary

This notebook looks only at bookings that purchased at least one EMD. It is useful for understanding buyer preferences, baskets, and product mix, but it should not replace the full-data conversion notebook.

## 1. Buyer subset overview

- Buyer bookings analyzed: **44030**.
- Average purchased EMD count per buyer: **1.04**.
- Average ancillary spend per buyer: **13.12**.
- Offer-to-purchase rate within buyer bookings: **27.02%**.

## 2. Which EMDs dominate among buyers

Highest buyer-booking penetration:
- BAGGAGE: purchased in 59.71% of buyer bookings.
- FAST TRACK: purchased in 18.21% of buyer bookings.
- MEAL: purchased in 9.98% of buyer bookings.

Top revenue contributors within buyers:
- BAGGAGE: revenue 392588.02, share 67.96%.
- PET: revenue 94554.58, share 16.37%.
- SPECIAL EQUIPMENT: revenue 43444.69, share 7.52%.

## 3. Recommendation behavior within buyer bookings

- BAGGAGE: recommended uplift 25.41 percentage points.
- MEAL: recommended uplift 7.91 percentage points.
- FAST TRACK: recommended uplift 3.32 percentage points.
- BUSINESS LOUNGE: recommended uplift 2.53 percentage points.

## 4. Segment-level preferences

- DTD_BAND = 0-3: top purchased EMD is BAGGAGE with buyer penetration 49.91%.
- DTD_BAND = 15-30: top purchased EMD is BAGGAGE with buyer penetration 55.19%.
- DTD_BAND = 31-60: top purchased EMD is BAGGAGE with buyer penetration 61.35%.
- DTD_BAND = 4-7: top purchased EMD is BAGGAGE with buyer penetration 46.33%.
- DTD_BAND = 61+: top purchased EMD is BAGGAGE with buyer penetration 72.45%.
- DTD_BAND = 8-14: top purchased EMD is BAGGAGE with buyer penetration 51.94%.
- DTD_BAND = Missing DTD: top purchased EMD is BAGGAGE with buyer penetration 63.04%.
- FARE_BAND = High: top purchased EMD is BAGGAGE with buyer penetration 63.40%.
- FARE_BAND = Low: top purchased EMD is BAGGAGE with buyer penetration 46.33%.
- FARE_BAND = Medium: top purchased EMD is BAGGAGE with buyer penetration 53.26%.
- FARE_BAND = Very high: top purchased EMD is BAGGAGE with buyer penetration 72.89%.
- FARE_BAND = Very low: top purchased EMD is BAGGAGE with buyer penetration 41.12%.

## 5. Basket and affinity patterns

- Bundle `BAGGAGE` appears in 25100 buyer bookings (57.01% of buyers).
- Bundle `FAST TRACK` appears in 7294 buyer bookings (16.57% of buyers).
- Bundle `PET` appears in 3825 buyer bookings (8.69% of buyers).
- Bundle `MEAL` appears in 3824 buyer bookings (8.68% of buyers).
- Bundle `SPECIAL EQUIPMENT` appears in 1615 buyer bookings (3.67% of buyers).
- Bundle `BUSINESS LOUNGE` appears in 681 buyer bookings (1.55% of buyers).
- Bundle `BAGGAGE|PET` appears in 372 buyer bookings (0.84% of buyers).
- Bundle `BAGGAGE|FAST TRACK` appears in 299 buyer bookings (0.68% of buyers).
- Bundle `BAGGAGE|MEAL` appears in 235 buyer bookings (0.53% of buyers).
- Bundle `FAST TRACK|MEAL` appears in 227 buyer bookings (0.52% of buyers).

Strongest pairwise associations with at least 25 buyer bookings:
- FAST TRACK -> BUSINESS LOUNGE: confidence 0.84%, lift 0.46, support among buyers 0.15%.
- BUSINESS LOUNGE -> FAST TRACK: confidence 8.36%, lift 0.46, support among buyers 0.15%.
- MEAL -> BUSINESS LOUNGE: confidence 0.71%, lift 0.39, support among buyers 0.07%.
- BUSINESS LOUNGE -> MEAL: confidence 3.87%, lift 0.39, support among buyers 0.07%.
- FAST TRACK -> MEAL: confidence 3.18%, lift 0.32, support among buyers 0.58%.
- MEAL -> FAST TRACK: confidence 5.80%, lift 0.32, support among buyers 0.58%.
- SPECIAL EQUIPMENT -> BAGGAGE: confidence 11.99%, lift 0.20, support among buyers 0.52%.
- BAGGAGE -> SPECIAL EQUIPMENT: confidence 0.87%, lift 0.20, support among buyers 0.52%.

## 6. Practical reading

- This subset tells us what buyers choose once they are already in the ancillary-buying population.
- It is especially useful for cross-sell design, bundle ideas, and segment-level preference maps.
- It should be paired with the full-data notebook whenever we want to compare buyers vs non-buyers.