# Independent invented loss/quote domain correction

The first block check compared quote attribution on every ready query with
loss-cell log ratios, which are intentionally zero outside positive-Y scoring
cells. Two manufactured zero/NaN labels therefore differed. The comparison
now uses ready AND original positive-Y mask; the separate forecast attribution
identity still covers every ready quote in the primary pure check. No actual
source/HEAD/Y/loss was opened, and no primary mask/formula/tolerance changed.

The final candidate also explicitly checks train_v22<cut. The preliminary
independent projection fixture omitted train_v and stopped with KeyError
before any calculation. It now supplies the original-schema manufactured
strictly mature triple. No actual archive, primary code or threshold changed.
