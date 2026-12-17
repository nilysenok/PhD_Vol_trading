# Pure841 verification history, no model exposure

finite_proof.py passed under-Werror after one synthetic assertion repair.
The first attempt demanded BITWISE equality of independently float-centered
origin-age and cutoff-age. Their maximum difference1.11e-16 was arithmetic
rounding, not evidence against the exact duplicate. Replaced that assertion
with exact Fraction centering identity. No model HP, source data, gradient
certificate or forecast tolerance was changed. No source/native inputs,
optimization/fit, outcomes or current quality were read/computed by the proof.
