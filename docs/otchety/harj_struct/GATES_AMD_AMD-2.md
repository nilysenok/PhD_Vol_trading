# GATES AMD-2 (kodir): `amd_walk.py`; 14.11.2026

### G2.1
CHECK: `python3 -W ignore -m models_v2.s18.amd_walk --check-steps`
EXPECT: `--check-steps: ok`, код 0
EVIDENCE: `--check-steps: ok`, rc=0

### G2.2
CHECK: `python3 -W ignore -m models_v2.s18.amd_walk --check-nest`
EXPECT: `--check-nest: ok`, код 0
EVIDENCE: `--check-nest: ok`, rc=0 (3 месяца: первый активный, средний, последний)

### G2.3
CHECK: `python3 -W ignore -m models_v2.s18.amd_walk --probe L3 0`
EXPECT: сек и доли λ*; Q конечны, код 0
EVIDENCE: `L3 r=0: проход 6.7 с; Q_F 0.245664, Q_fr 0.247121; λ* {0.1: 0.68, 0.0: 0.147, 0.01: 0.133, 0.001: 0.04}; γ̂ медиана (0.023, 0.017)`; `--probe: ok`, rc=0
