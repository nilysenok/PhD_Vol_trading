# GATES AMD-1 (kodir): `amd_guard.py`, `amd_world.py`; 14.11.2026

### G1.1 — сторож
CHECK: `python3 -W ignore -m models_v2.s18.amd_world --check-guard`
EXPECT: `--check-guard: ok`, код 0
EVIDENCE: `--check-guard: ok`, rc=0 (самопроверка `python3 -W ignore models_v2/s18/amd_guard.py` → `amd_guard: ok`)

### G1.2 — мир без rv
CHECK: `python3 -W ignore -m models_v2.s18.amd_world --check-world`
EXPECT: `--check-world: ok`, код 0
EVIDENCE: `--check-world: ok`, rc=0 (g_s0 = 0.0027506422160194213 побитно и по CSV как строка; активных 1549; пул последнего месяца 2192; Y(mem, 0) побитно)
