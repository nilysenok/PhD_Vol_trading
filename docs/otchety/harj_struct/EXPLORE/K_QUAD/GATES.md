# GATES — Ж-280 п. 1, протокол и воспроизведение квадратичной точки K1a (0,212582), kodir, 16.11.2026

## G1 — PROTOCOL.md записан по 7 пунктам
CHECK: grep -c "^## П[1-7]\." docs/otchety/harj_struct/EXPLORE/K_QUAD/PROTOCOL.md
EXPECT: 7
EVIDENCE: 7 (проверено ниже, rc 0)

## G2 — воспроизведение: QLIKE совпал с 0,212582 (6 знаков), Δ к S-RCK −1,137 %, к K1 −0,681 %
CHECK: OMP_NUM_THREADS=1 python3 -W ignore scratchpad/kq/repro.py (без -I: numpy в user-site)
EXPECT: QLIKE 0.212582, d vs SRCK -1.137%, vs honest K1 -0.681%
EVIDENCE: «EXT точка с квадр. членами: QLIKE 0.212582  d vs SRCK -1.137%  vs honest K1 -0.681%»; полное 0.212582451365; rc 0

## G3 — ряд и MANIFEST.json записаны отдельно
CHECK: ls data/regen/harj_struct/EXPLORE/K_QUAD/
EXPECT: K1a_quad_explore.parquet MANIFEST.json
EVIDENCE: K1a_quad_explore.parquet (sha 78ce0493…), MANIFEST.json (sha 10a8cc2b…)

## G4 — W1–W4 не тронуты
CHECK: PYTHONPATH=. python3 -m models_v2.s18.w1_guard --wave W4 --compare (без -I: -I убирает cwd из пути)
EXPECT: rc 0
EVIDENCE: «compare: ok, охраняемые файлы не изменены», rc 0

## ABANDON

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0
