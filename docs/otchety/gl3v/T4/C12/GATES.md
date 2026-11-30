# GATES — лист Р7-C12 (kodir, гибрид цикл 12, 30.11.2026)

Шаблон — `templates/GATES.md`. Рабочая копия `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v` (ветка `gl3-v`). Команды — из корня копии с `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, без перенаправлений. Карточка — `C12_CARD.md`, архитектура — `ARH12.md` (не менять).
Владение: `models_v2/gl3v/t4c12/`, `data/regen/gl3v/T4/T4C12*`, `docs/otchety/gl3v/T4/C12/` (кроме `ARH12.md`, `C12_CARD.md`, `GATES_ARH12.md`, `diag/`), `tests/test_gl3v_t4c12_*.py`.
Закрыто 11 из 11 (G11 — ручной). Отступления — `C12_DEV.md` (DEVIATIONS) и `C12_FULL.md`.

## G1 — K12-0: кадры трёх h, PIN sha входов, сторож dev, ℓ5 и правило ❓ 2
CHECK: `python3 -W ignore -m models_v2.gl3v.t4c12.kadr12 --check`
EXPECT: rc 0, последняя строка `OK`; М17 dev баз: HG 0,26337, HH½ 0,26955, P5½ 0,36513, F5c 0,36094, L[S4.S1] h5 0,36849, HS22 0,49577, X[Kc] h22 0,53489; NaN ℓ5 = 0; последние 4 даты dev взяты из `T4C8H5.F.full_h5.parquet`, на общих строках побитно
EVIDENCE: выполнено при K12-0 (вывод `--check`: все М17 баз совпали с карточкой, ℓ5 NaN 0, 68 строк из full-ряда); код возврата 0. Повторно `run12 --check` (G5) читает те же кадры — «ок».

## G2 — K12-1: известные ответы (вложение, разд. 3 п. 1, 2, 4, 5, 6 карточки)
CHECK: `python3 -m pytest -q tests/test_gl3v_t4c12_known.py`
EXPECT: все тесты passed (HGT при 13 входах = HG побитно; 0 деревьев = HH½; F5s при L = R2 = F5c до 1e-12; HS22s при X = K3 = HS22 до 1e-12; HGTMb без ограничений и с 14 входами = HGT побитно; ℓ5 ≡ const печатает М17)
EVIDENCE: 13 passed (в общем прогоне листа `C12_SLOW=1 pytest -q tests/test_gl3v_t4c12_*.py`: 65 passed in 118.47s, rc 0)

## G3 — K12-2: мутанты М1–М16 пойманы тестами
CHECK: `python3 -m pytest -q tests/test_gl3v_t4c12_mut_pit.py tests/test_gl3v_t4c12_mut_rule.py tests/test_gl3v_t4c12_mut_reg.py`
EXPECT: все passed; у каждого из М1–М16 хотя бы один тест «мутант пойман»
EVIDENCE: 13 (М1–М10) + 10 (М11–М14) + 9 (М15–М16) = 32 passed; входят в 65 passed общего прогона

## G4 — K12-3: регистрация 16 строк до счёта, код и параметры зафиксированы
CHECK: `python3 -W ignore -m models_v2.gl3v.t4c12.reg12 --dry-run`, затем `--write`; после — `grep -c "T4C12" docs/otchety/gl3v/REESTR.csv`
EXPECT: dry-run — 16 пар, без записи; после `--write` — 16 строк `reg` dev (H1 — 9, H5 — 3, H22 — 4, считая B0 и G), до первой строки `res`; N цикла = 13 (без B0)
EVIDENCE: dry-run и `--write` выполнены до счёта (rc 0, 16 пар, `code_sha 50b3b3e9da6c`); `reg12.n_own` = 13. Итого строк `T4C12` в реестре сейчас 41 = 16 reg dev + 13 res dev + 6 reg full + 6 res full; `git diff --numstat REESTR.csv`: 41 добавлено, 0 удалено

## G5 — K12-4: счёт dev (h1, h5, h22), R1 и (42), к1, к2, результаты в реестр
CHECK: `python3 -W ignore -m models_v2.gl3v.t4c12.run12 --h 1`, `--h 5`, `--h 22`, затем `python3 -W ignore -m models_v2.gl3v.t4c12.run12 --check`
EXPECT: rc 0; ряды `data/regen/gl3v/T4/T4C12H{1,5,22}.unit_h*_O.pkl`; 13 результатов dev в реестре (8 h1, 2 h5, 3 h22: каждая пара кроме B0 и Г-пар — Г-пары задним числом без `res`); `--check` — «ок» для трёх h
EVIDENCE: `run12 --check`: `h1: ок`, `h5: ок`, `h22: ок`, `check: ок` (rc 0); время счёта h1 ≈ 76 с, h5 ≈ 1,8 с, h22 ≈ 2,3 с; 13 строк `res` dev

## G6 — K12-5: отчёт dev генератором, `--check` не пишет и сверяет
CHECK: `python3 -W ignore -m models_v2.gl3v.t4c12.rep12 --write dev`, затем `python3 -W ignore -m models_v2.gl3v.t4c12.rep12 --check dev`
EXPECT: `C12_DEV.md`, `C12_R1.csv`, `C12_MECH.csv`, `C12_SIMP.csv`, `C12_YEARS.csv`, `C12_TICK.csv`; `--check` rc 0 «ok (только проверка)»; sha кода и карточек в шапке — из записи расчёта (реестр)
EVIDENCE: `--write dev` → `ok (записано)`; `--check dev` (повторно после full) → `ok (только проверка)`, rc 0

## G7 — K12-6: full принятых (только принятые на dev; 2022–2025 отдельной строкой)
CHECK: `python3 -W ignore -m models_v2.gl3v.t4c12.full12 --dry-run <h>`, `reg <h>`, `calc <h>` для принятых; `python3 -W ignore -m models_v2.gl3v.t4c12.rep12 --write full`, затем `--check full`
EXPECT: `C12_FULL.md`, `C12_FULL*.csv`; ряд full dev-часть побитно = ряд dev; роли сравнения читаются из манифеста FIX; не принято — full не считается и пишется причина
EVIDENCE: dry-run трёх h ок; reg: 3 + 1 + 2 = 6 пар full до счёта; calc: h5 F5s, h22 HS22s и HS22ss, h1 F, C1k, C2k (≈ 3,5 мин); `rep12 --write full` → `ok (записано)`; `rep12 --check full` → `ok (только проверка)`, rc 0. Тесты `tests/test_gl3v_t4c12_full.py`: 17 passed

## G8 — все тесты листа зелёные
CHECK: `C12_SLOW=1 python3 -m pytest -q tests/test_gl3v_t4c12_*.py`
EXPECT: passed, 0 failed
EVIDENCE: `65 passed in 118.47s (0:01:58)`, rc 0

## G9 — запреты: не читались `.env`, `test_locked/`, `data/fwd*`, `data/dre_fwd/`, даты ≥ 2026-03-02; чужие файлы не менялись
CHECK: `grep -rnE "fwd|test_locked|\.env|dre_fwd" models_v2/gl3v/t4c12 tests/test_gl3v_t4c12_*.py tests/gl3v_t4c12_helpers.py`; `git status --porcelain` по путям листа вне владения
EXPECT: запрещённого в коде 0; вне владения изменений от листа нет
EVIDENCE: два совпадения, оба безвредны: `run12.py:16` (слово `OMP`-переменные: совпал шаблон `.env` в `os.environ`) и `test_gl3v_t4c12_h1slow.py:15` (`os.environ.get`); обращений к запрещённым путям нет. Даты full ≤ 2025-12-31, t⁺ < 2026-03-02 (тест `test_real_full_has_no_dates_from_2026_…`). Неотслеженные файлы в `data/regen/gl3v/T4/` (`R4*.log`, `C1_m10_tables*.json`, `T4C11A*`) — соседних листов, не менялись

## G10 — реестр только дополнен, файлы кода ≤ 300 строк
CHECK: `git diff --numstat docs/otchety/gl3v/REESTR.csv`; `wc -l models_v2/gl3v/t4c12/*.py`
EXPECT: удалений 0; ни один файл > 300 строк
EVIDENCE: `41  0  REESTR.csv`; максимум — `full12.py` 270 строк, `kadr12.py` 237

## G11 — числа ответа перемерены из файлов в момент отчёта
CHECK: ручной гейт (числа ответа берутся из `C12_DEV.md`, `C12_FULL.md`, журнала запусков; выражение командой невозможно — сверка таблиц с текстом)
EXPECT: каждая цифра ответа есть в файле отчёта
EVIDENCE: числа ответа взяты из строк «Итог» `C12_DEV.md` и `C12_FULL.md` (прочитаны в момент отчёта)
