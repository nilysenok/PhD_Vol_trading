# GATES — Р7-HJ: HAR-J цикл C10 (h = 22 улучшение и упрощение, h = 5 упрощение), kodir, 30.11.2026

Записан до первой правки кода (карточка `CARD.md` — до регистрации и счёта). **Закрыто 12 из 12** (EVIDENCE — выводы команд 30.11.2026, 13:5x–14:1x MSK).

## G1 — вход: rsv_pos + rsv_neg = rv; rkurt и rv из одних внутридневных доходностей; dev-срез; первая строка журнала шага
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_feat.py -k inputs; файл dev_inputs.csv
EXPECT: тождество с допуском 1e-12; ошибка при нарушении; dev_inputs.csv — первая таблица шага
EVIDENCE: pytest `-k inputs` — зелёные (проверка отказов по каждому нарушению и заполнению панели); `dev_inputs.csv`: n_rows 32426, 17 бумаг, last_date 2021-12-30, max_rel_identity 2.4e-16, n_rv_le0 0, n_nan 0, rkurt ∈ [0,0143; 0,9991], n_panel_changed 0; раздел 1 `C10_DEV.md`. rkurt и rv — в одной панели признаков (источник `features_diss`; проверка «те же доходности» — только тождеством и диапазоном, исходных доходностей в панели нет: оговорка).

## G2 — карточка до счёта; 29 пар dev регистрируются до расчёта; неизвестный флаг без записи; тесты не пишут в боевой реестр
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_run.py; python3 -W ignore -m models_v2.gl3v.t1c10.c10_run --reg
EXPECT: зелёные; пары `T1-C10-*` в реестре раньше рядов `T1c10.*`; code_sha и params_sha = текущие
EVIDENCE: `--reg` 13:54:28 → «зарегистрировано новых пар: 29»; zapusk C10-dev стартовал 13:55:02; `test_real_series_files_are_not_older_than_their_registration` зелёный; код sha 507e0bbc2a0b, карточка sha 17f7eab66f0b (совпадают с `dev_reg.csv`/реестром); pytest run — 10 passed

## G3 — вложение: s ≡ 0 (RS⁺ = RS⁻ = RV/2), √rkurt ≡ 0 → ряд B0 побитно; движок на реальном dev = FINAL h22 побитно
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_eng.py
EXPECT: зелёные; max |Δ ln F| = 0.0
EVIDENCE: pytest eng — зелёные (RS1, Q1, RSQ на синтетике побитно; нулевые столбцы исключены, коэффициенты ровно 0); реальный dev: `nest_B0_vs_engine = nest_RS1 = nest_Q1 = nest_RSQ = 0.0` (`dev_inputs.csv`); B0 моего движка = `t1.engine.base_forecast` побитно, и сохранённый FINAL h22: 21097 из 21097 строк, max |f − f_s| = 0.0 (замер до регистрации, скрипт в scratchpad).

## G4 — PIT: полувариации дня d+1, rkurt по всей выборке, окно доли скачка в d+1 ловятся; возмущение после d не меняет прогнозы ≤ d
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_feat.py tests/test_gl3v_t1c10_eng.py -k "pit or mutant or see or future"
EXPECT: зелёные, мутанты ловятся
EVIDENCE: pytest — зелёные: мутанты `share_of_next_day`, `rkurt_whole_sample_normalisation`, `jump_window_with_next_day`, `training_with_test_year` ловятся; положительный контроль (возмущение с 2019 меняет шаги ≥ 2020) есть

## G5 — контроли CL, CM, CU и правило принятия (каждое условие 1–5 в одиночку отклоняет; абляция RSQ)
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_ctrl.py
EXPECT: зелёные
EVIDENCE: pytest ctrl — зелёные; мутанты «снят CL», «снят p перестановок», «снята абляция» ловятся; граница p перестановок (k = 1 проходит, k = 2 нет)

## G6 — h = 5: σ̂² с p = наклоны + свободные члены бумаг, K1 внутри модели, E1 = сумма логарифмов; вложение в Cjfe / S4 побитно; мутанты
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_eng.py -k "k1 or e1 or sigma or h5 or cjfe or param"
EXPECT: зелёные
EVIDENCE: pytest — зелёные; K1 = Cjfe + σ̂²/2 на синтетике; мутанты «σ̂² без σ̂²/2→σ̂²» и «σ̂² без степеней свободы» ловятся; реальный dev: Cjfe КЛ0 h = 5 моего движка = сохранённый `T1s4.Cjfe.KL0.dev.h5.parquet` побитно (21386 строк, max |Δ ln f| = 0.0). Отдельного файла `test_gl3v_t1c10_h5.py` нет — тесты h = 5 в `_eng.py`.

## G7 — dev: RS1, Q1, RSQ, контроли, J1a, J1b, K1, E1 (и Z.K1E1 при двух принятых); decision.json, dev_*.csv; результаты пар в реестре
CHECK: zapusk C10-dev: python3 -W ignore -m models_v2.gl3v.t1c10.c10_run --dev
EXPECT: rc 0; таблицы и decision.json; res-строки всех зарегистрированных dev-пар
EVIDENCE: zapusk C10-dev: ok, rc 0, 13:55:02–13:55:09; `decision.json`, `dev_*.csv` созданы; Z.K1E1 не считалась (K1 не прошёл (42)) — условие карточки; реестр: 29 dev-пар цикла, у каждой есть res-строка (после full — 32 reg и 32 res, непарных нет)

## G8 — КЛ выбирается только на dev; full читает КЛ из decision.json (мутант «КЛ по full» ловится)
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_run.py -k kl
EXPECT: зелёные
EVIDENCE: pytest `-k kl` — `test_kl_selection_refuses_full_window_series` зелёный (ряд с t⁺ > 31.12.2021 → ValueError); `decision.json` содержит `selected_kl` (J1a KL0, J1b KL0, K1 KL0, E1 KL1), full взял именно их (`full_simp_rows.csv`)

## G9 — full только принятым; без принятых — отказ ДО регистрации; регистрация перед счётом
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_run.py -k full; zapusk C10-full: c10_run --full
EXPECT: зелёные; отказ rc 1 без записи без принятых; в бою — по decision.json
EVIDENCE: pytest — зелёные (отказ без решения / без принятых / только имена контролей: реестр не тронут; регистрация до расчёта); zapusk C10-full: ok, rc 0, 13:56:06–13:56:09; `full_reg.csv`: T1-C10-FJ1a, FJ1b (h = 22), FE1 (h = 5) — три пары, ровно принятые на dev (RS1/Q1/RSQ не приняты, на full не считались)

## G10 — отчёты C10_DEV.md, C10_FULL.md генератором: --write, --check (по снимку, реестр не читает, ничего не пишет), неизвестный флаг — отказ
CHECK: c10_report --write; c10_report --check; c10_report --help; python3 -W ignore -m pytest -q tests/test_gl3v_t1c10_report.py
EXPECT: OK; rc 2 на неизвестном флаге; зелёные
EVIDENCE: `--write` → `--check`: «OK» (дважды); `--chek` → rc 2 без записи (тест); pytest report — зелёные: подменённое число, перевёрнутое слово, знак потери, флаг цели ловятся; в генераторе нет вписанных результатов и обращений к реестру

## G11 — владение и размеры: файлы ≤ 200 строк; правки только в своём списке; закрытые циклы, FIX, чужие тесты не менялись
CHECK: wc -l models_v2/gl3v/t1c10/*.py tests/test_gl3v_t1c10_*.py; git status --porcelain
EXPECT: ≤ 200; изменены только t1c10/, tests/test_gl3v_t1c10_*.py, T1/C10/, data/regen/gl3v/T1/T1c10.*, дозапись REESTR.csv и ZAPUSKI.csv
EVIDENCE: максимум 163 строки (`c10_run.py`); `tests/gl3v_t1c10_helpers.py` — новый общий помощник (свой). Изменения чужих файлов (COVERAGE, FIG, t3c10h22 и др.) — соседних листов, мной не правились. Весь pytest `tests/test_gl3v_t1c10_*.py`: 62 passed.

## G12 — подстановка RV ≤ 0 (Д4) названа в карточке; число подстановок на dev — 0 (замер), на full — в отчёте
CHECK: grep -n "Д4" docs/otchety/gl3v/T1/C10/CARD.md; dev_inputs.csv
EXPECT: раздел 2 карточки; n_rv_le0 = 0 на dev
EVIDENCE: карточка, раздел 2 «Подстановка RV ≤ 0 (Д4)»; dev n_rv_le0 = 0; full: n_rv_le0 = 4 и n_rv_subst = 4 (`full_inputs.csv`, раздел «Вход full» `C10_FULL.md`)
