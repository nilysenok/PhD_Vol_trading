# GATES — AMD: листы локализации подавления сигнала в синтетике К2 (Ж-269 п. 1–2), составил arhitektor 14.11.2026; исполнители — по листам `AMD_PLAN.md` разд. 8

Общие условия всех листов:
- Реальная RV t⁺ не читается: сторож `amd_guard.install()` стоит первым, `am_walk.ctx` и `x1_w3_core.load` не вызываются.
- `S_AM_*`, `am_*.py`, `r_*.py`, `cm_*.py`, `iv_syn.py`, `ALL_TRIALS.csv`, `CHECKPOINT.json` не меняются.
- ≤ 2 процессов. Мутанты — копии через `AMD_MUT_DIR`, не в боевом дереве.
- Вход каждого листа — `AMD_PLAN.md` (sha256 фиксирует дирижёр в задании листа).

## AMD-1 (kodir): `amd_guard.py`, `amd_world.py`

### G1.1 — сторож: ни одного чтения с rv, явный запрос rv отклоняется
CHECK: `python3 -W ignore -m models_v2.s18.amd_world --check-guard`
EXPECT: `--check-guard: ok` (READ_LOG без rv; `read_parquet(w5g, columns=["d","rv"])` → SystemExit), код 0
EVIDENCE: pending

### G1.2 — мир без rv воспроизводит g_s(0) и lnf0
CHECK: `python3 -W ignore -m models_v2.s18.amd_world --check-world`
EXPECT: `--check-world: ok`, код 0. Проверяется: g_s0() = 0.0027506422160194213 побитно (`A.g_s.0`); `ctx(kind, y).lnf0` = мир побитно; n активных 1549, пул последнего месяца 2192; Y(«память», r) = exp(lnF*)·`am_syn.noise_of(r)` побитно
EVIDENCE: pending

## AMD-2 (kodir): `amd_walk.py`

### G2.1 — соседние ступени (оба пути) отличаются ровно одним звеном
CHECK: `python3 -W ignore -m models_v2.s18.amd_walk --check-steps`
EXPECT: `--check-steps: ok` (L0→L1, L1→L2, L2→L3, L0→P1, P1→L2 — по одному полю; шпион `fit_r` на одном месяце: (mode, lam) = объявленным), код 0
EVIDENCE: pending

### G2.2 — вложения: L3 = `r_walk.fit_month`, `choose_tie` при `decide = r_walk.decide` = `r_walk.choose`
CHECK: `python3 -W ignore -m models_v2.s18.amd_walk --check-nest`
EXPECT: `--check-nest: ok` (побитно на трёх месяцах: первый активный, средний, последний; «память», r = 0), код 0
EVIDENCE: pending

### G2.3 — проба: время прохода и λ* одного повтора
CHECK: `python3 -W ignore -m models_v2.s18.amd_walk --probe L3 0`
EXPECT: печать сек прохода и долей λ*; Q_fr, Q_F ряда AM конечны, код 0
EVIDENCE: pending

## AMD-T1 (тестировщик): `tests/test_s18_amd_world.py`, `tests/test_s18_amd_walk.py`

### GT1.1 — тесты проходят на боевом коде
CHECK: `python3 -m pytest tests/test_s18_amd_world.py tests/test_s18_amd_walk.py -q`
EXPECT: `passed`, 0 failed, код 0
EVIDENCE: pending

### GT1.2 — мутации М1 (а, б, в), М2, М6, М9 пойманы
CHECK: `AMD_MUT_DIR=<копия> python3 -m pytest tests/test_s18_amd_world.py tests/test_s18_amd_walk.py -q -k mut`
EXPECT: каждый мутант роняет ≥ 1 тест; таблица «мутант → упавший тест» в отчёте листа; код обёртки 0
EVIDENCE: pending

## AMD-3 (kodir): `amd_run.py` и счёт

### G3.1 — все задачи посчитаны, части согласованы с ключом кода
CHECK: `python3 -W ignore -m models_v2.s18.amd_run --check`
EXPECT: `--check: ok` — `reps.parquet` содержит все (ступень × сценарий {mem, null} × ряд {AM, AMT} × r 0…7) = 9 проходов (L0, L1, L2, L3, P1, D-λ ×2, D-m, D-tie) × 32 строки; ключ кода совпадает; READ_LOG без rv; код 0
EVIDENCE: pending

### G3.2 — реестр и CHECKPOINT не тронуты счётом
CHECK: `shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv` до и после `--write`
EXPECT: суммы равны
EVIDENCE: pending

## AMD-4 (kodir): `amd_tab.py`

### G4.1 — L4 воспроизводит прежний допуск
CHECK: `python3 -W ignore -m models_v2.s18.amd_tab --check-repro`
EXPECT: `--check-repro: ok` — `S.mem|null.AM|AMT.Q`, `.Qfr`, `S.mem.AM.share_s` = 0.137061131983525, `S.mem|null.AM.dq_pct`, `S.*.AM.theta_last.*` побитно по `S_AM_SYN.csv`; код 0
EVIDENCE: pending

### G4.2 — λ_fix, вердикты, тождество телескопа, перестановка выведены кодом по правилу разд. 5
CHECK: `python3 -W ignore -m models_v2.s18.amd_tab --check`
EXPECT: `--check: ok` — пересчёт `AMD_LADDER.csv` из `reps.parquet` равен файлу; Σ Δ = share(L0) − share(L4) (≤ 1e-12); λ_fix = мода L3 «память» AM; `--check` ничего не пишет (sha всех выходов до и после); код 0
EVIDENCE: pending

## AMD-5 (kodir): `amd_doc.py`

### G5.1 — отчёт выведен из таблицы, первая строка — ответ «что подавляло эффект в прежней К2»
CHECK: `python3 -W ignore -m models_v2.s18.amd_doc --check`
EXPECT: `--check: ok` (каждое число отчёта есть в `AMD_LADDER.csv`; вердикты ступеней совпадают; в генераторе нет вписанных чисел; `--check` ничего не пишет), код 0
EVIDENCE: pending

## AMD-T2 (тестировщик): `tests/test_s18_amd_tab.py`, `tests/test_s18_amd_doc.py`

### GT2.1 — тесты проходят на боевом коде
CHECK: `python3 -m pytest tests/test_s18_amd_tab.py tests/test_s18_amd_doc.py -q` (медленный — `AMD_SLOW=1`)
EXPECT: `passed`, 0 failed, код 0
EVIDENCE: pending

### GT2.2 — мутации М3, М4, М5, М7, М8, М10, М11, М12 пойманы
CHECK: `AMD_MUT_DIR=<копия> AMD_SLOW=1 python3 -m pytest tests/test_s18_amd_tab.py tests/test_s18_amd_doc.py -q -k mut`
EXPECT: каждый мутант роняет ≥ 1 тест; таблица «мутант → упавший тест»; код обёртки 0
EVIDENCE: pending

## AMD-V (proveryayushchiy)

### GV.1 — независимый пересчёт
CHECK: РУЧНОЙ — пересчёт своим кодом без импорта `amd_tab`; итог — файл `AMD_VERIFY.md`
EXPECT: share и вердикты всех ступеней из `reps.parquet`; повтор L0 и L3 для r = 0 через `r_loss`/`r_walk` совпадает со строкой `reps.parquet` побитно; вердикт «годен / годен с оговорками / не годен» в `AMD_VERIFY.md`
EVIDENCE: pending

## Интеграционные гейты ветки
- **GI.1** — все `--check` AMD (world, walk, run, tab, doc) дают ok подряд, и `python3 guard_chk`-аналог дирижёра показывает: защищённые файлы не менялись. EVIDENCE: pending
- **GI.2** — регрессия: `python3 -m pytest tests/test_s18_am_*.py -q` — как до AMD (число passed то же). EVIDENCE: pending

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Реестр
закрыто 0 из 17; ABANDON: 0; pending: 17 (листы ещё не начаты; гейты исполнителей)
