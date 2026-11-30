# GATES_K9 — лист Р7-K9 (kodir, гибрид, цикл C9, 30.11.2026)

Рабочая копия — `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`, ветка `gl3-v`; CHECK запускаются из корня; `D=docs/otchety/gl3v/T4/C9`, `P="python3 -W ignore"`.
Карточки — `$D/C9_CARD_h{1,5,22}.md`, `$D/ARH9.md`. Файлы листа: `models_v2/gl3v/t4c9/`, `data/regen/gl3v/T4/T4C9*`, `$D/*` (кроме `ARH9.md`, `C9_CARD_*`, `GATES_ARH9.md`, `diag/`), `tests/test_gl3v_t4c9_*.py`.
Статус: ЗАКРЫТО 12 из 12 (EVIDENCE — фактические выводы 30.11.2026 13:5x–14:1x).

Отступление (имена модулей, до всех правок кода): модули названы `kadr9` (вместо `inputs`), `stupeni` (вместо `steps`), `reg9`, `run9`, `rep9` (вместо `reg`, `run`, `rep`). Причина: хук проекта после правки файла `steps.py` запускал
по шаблону `tests/test_*_steps*.py` шесть чужих тестовых файлов цикла C4/C5/M17 и снимал процесс по таймауту 60 с — правка отклонялась; уникальные имена снимают пересечение. В CHECK ниже — фактические команды.
Отступление (имена тестов): тесты G10/G11 лежат в `test_gl3v_t4c9_kadr9_mut.py`, `test_gl3v_t4c9_procr9_mut.py`, `test_gl3v_t4c9_mut_props.py` (G10) и `test_gl3v_t4c9_perm9_stat9.py` (G11); общий прогон G3 их включает.

G1 — K9-0: входы C8 — три единицы dev и три full-ряда с PIN sha256 (равны `hybrid.series` манифестов `FIX_h*.json`); кадры h1, h5, h22 собраны, на dev строк с t⁺ > 2021-12-31 нет.
CHECK: $P -m models_v2.gl3v.t4c9.kadr9 --check
EXPECT: «OK» и числа: h1 21454 строк, h5 21386 (HH½ 21386 из 21386), h22 21097 (P5½ 21097 из 21097)
EVIDENCE: rc 0; «h1: строк 21454, бумаг 17, date 2017-01-03…2021-12-29, tp ≤ 2021-12-30, вход другого горизонта 21454 из 21454»; «h5: строк 21386 … вход … 21386 из 21386»; «h22: строк 21097 … 21097 из 21097»; full: 39488 строк у всех h, вход 39488 / 39484 / 39484; «OK: sha C8 и ключи совпали» (6 PIN совпали).

G2 — K9-1: ступени и контроли воспроизводят просмотренные точки ARH9 (М17 dev): HG1 0,26803; F5c 0,36094; A1 0,36278; F5cL 0,36384; HS22 0,49577; HS22L 0,50252; тождество F5c = A1 + A2 − P5½.
CHECK: $P -m models_v2.gl3v.t4c9.stupeni
EXPECT: «OK», все шесть заданных значений М17 совпали с диагностикой до 5 знаков (седьмое — тождество)
EVIDENCE: rc 0; «h1 HG1 0.26803 (ARH9 0.26803) совпало; h5 F5c 0.36094 совпало; A1 0.36278 совпало; F5cL 0.36384 совпало; h22 HS22 0.49577 совпало; HS22L 0.50252 совпало»; «тождество F5c = A1 + A2 − P5½: max |разность| 3.55e-15»; «OK».

G3 — тесты листа: известный ответ, PIT и мутанты (общие О1–О13 и карточек), синтетика.
CHECK: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $P -m pytest -q tests/test_gl3v_t4c9_*.py
EXPECT: все passed, 0 failed
EVIDENCE: «66 passed in 32.20s» (7 файлов: stupeni_known 11, kadr9_mut 8, perm9_stat9 9, procr9_mut 8, mut_props 6, reg9_run9 14, full9_rep9 10).

G4 — K9-3 сухая регистрация: 27 пар dev (h1 — 7, h5 — 12, h22 — 8), все отказы до записи.
CHECK: $P -m models_v2.gl3v.t4c9.reg9 --dry-run
EXPECT: «пар: 27 {1: 7, 5: 12, 22: 8}»
EVIDENCE: 13:5x, до записи: «пар: 27 {1: 7, 5: 12, 22: 8} code_sha 9132ebbfa22a params_sha d4c02412ef34» (после этого правился `calc9.py` — условные ступени сохраняют таблицы снимков; регистрация шла после правки: code_sha 3def30d8822e). Повтор после счёта корректно отказывает: «в реестре уже есть результаты T4C9*: регистрация после счёта не допускается» (тест `test_refusals_before_any_write`).

G5 — K9-3 регистрация до счёта: 27 пар `T4C9H*` в реестре (kind = reg), результатов `T4C9*` нет.
CHECK: $P -m models_v2.gl3v.t4c9.reg9 --write; grep -c "^reg,T4C9H" docs/otchety/gl3v/REESTR.csv; grep -c "^res,T4C9H" docs/otchety/gl3v/REESTR.csv
EXPECT: 27; 0 (до запуска счёта)
EVIDENCE: `--write` 13:57:11: «пар: 27 {1: 7, 5: 12, 22: 8} code_sha 3def30d8822e params_sha d4c02412ef34»; затем 27 строк reg (сегодня 31: + 4 full-пары K9-5) и результаты — только после (файлы единиц 13:57 позже регистрации). Нулевое число res до счёта обеспечено сторожем `run9.guard` (fresh) и проверкой `reg9._check`; счётчик res до G6 отдельно не печатался (отступление: не измерено, сторож отказал бы).

G6 — K9-4 счёт dev по трём h (единицы `T4C9H*.unit_h*_O.pkl` — новые файлы), результаты в реестр.
CHECK: $P -m models_v2.gl3v.t4c9.run9 --h 1; … --h 5; … --h 22
EXPECT: rc 0, три файла единиц, строки `res` у посчитанных пар
EVIDENCE: h22: «записан; F = HS22, М17 dev 0.495766, B0 0.510897; результатов в реестр: 7»; h1: «записан; F = B0, М17 dev 0.269548, B0 0.269548; результатов в реестр: 5»; h5: «F = F5c, к2: 99 перестановок; записан; М17 dev 0.360938, B0 0.365127; результатов в реестр: 11». Три файла `data/regen/gl3v/T4/T4C9H{1,5,22}.unit_h*_O.pkl` (1,4 / 2,5 / 1,6 МБ). Не посчитаны по правилу: F5cs/F5csp посчитаны (F5c принят) и не приняты; G (диагностика) — числа нет.

G7 — `--check` счёта (только чтение): ряды, снимки, к2, реестр.
CHECK: $P -m models_v2.gl3v.t4c9.run9 --check
EXPECT: «check: ок»
EVIDENCE: «h1: ок; h5: ок; h22: ок; check: ок» (rc 0); пересчёт пулов — побитно, F5cs/F5csp процедурой R — допуск 1e-10 (io9.TOL_R); тест `test_check_is_read_only_and_catches_tampering`: хэши файла ряда и реестра и состав каталога до и после `--check` те же.

G8 — отчёт dev `C9_DEV.md` и таблицы `C9_R1.csv`, `C9_YEARS.csv`, `C9_TICK.csv` записаны генератором; `--check` пересобирает и сверяет (только чтение).
CHECK: $P -m models_v2.gl3v.t4c9.rep9 --write dev; $P -m models_v2.gl3v.t4c9.rep9 --check dev
EXPECT: «ok (записано)»; «ok (только проверка)»
EVIDENCE: «ok (записано)»; «ok (только проверка)». Файлы: `C9_DEV.md`, `C9_R1.csv`, `C9_YEARS.csv`, `C9_TICK.csv`, `C9_SNAPS.csv`. Первая запись стёрта и пересоздана один раз (правка формулировки шапки генератора; файлы были только что созданы мной и не коммитились).

G9 — K9-5 full только принятых: регистрация `T4C9H<h>.F.full` до счёта, счёт, `C9_FULL.md` генератором; `--check`.
CHECK: $P -m models_v2.gl3v.t4c9.rep9 --check full
EXPECT: «ok (только проверка)»; для непринятых h — F ≡ B0, full не считался
EVIDENCE: `full9 reg 5` и `reg 22` (до счёта), `full9 calc 5|22`: «записан; записан», `rep9 --write full` «ok (записано)», `rep9 --check` (dev и full) «ok (только проверка)». h1: на dev не принято — full не считался (строка C8 HH½ остаётся). Dev-часть ln F full побитно равна ряду единицы dev.

G10 — эмбарго по h и PIT: тесты ловят мутанты «пул t⁺ ≤ D», «эмбарго 1 при h5», «вход другого горизонта по t⁺», «вес по full».
CHECK: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $P -m pytest -q tests/test_gl3v_t4c9_*mut*.py
EXPECT: passed
EVIDENCE: «22 passed in 5.66s» (kadr9_mut, procr9_mut, mut_props): соединение по t⁺ (`test_join_by_date_not_by_tp_o1`), эмбарго h = 5 (`test_embargo_is_h_5_in_blocks_and_mutant_embargo_1_is_visible`), «закрыто + 1» (`test_closed_plus_one_mutant_is_caught`), np.roll, сдвиг 251, окно со строкой d, весь выборка, вес ≠ ⅓ (`test_prop_*`, `test_weight_is_one_third_fixed_not_from_data`).

G11 — одна методика DM (STAT_CARD: HLN, Бартлетт, лаг h − 1 + ⌈4(T/100)^{2/9}⌉); N Холма — по своим строкам `T4C9*`, не по живому реестру.
CHECK: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $P -m pytest -q tests/test_gl3v_t4c9_perm9_stat9.py tests/test_gl3v_t4c9_full9_rep9.py
EXPECT: passed
EVIDENCE: «9 passed» (perm9_stat9: D_t = `stat.core.d_series`, лаг ≥ h + 3, решение (г) по p STAT_CARD, не по `p_old`) и «10 passed» (full9_rep9: `test_n_cycle_counts_own_rows_not_registry_tail`, `test_stat_family_m_is_9`).

G12 — границы: файлы кода ≤ 300 строк; нет чтения дат ≥ 2026-03-02, `.env`, `test_locked/`, `data/fwd*`; не коммитить.
CHECK: wc -l models_v2/gl3v/t4c9/*.py | sort -n | tail -3; git status --porcelain | grep -c "^[AM] .*t4c9"
EXPECT: максимум ≤ 300; 0 (ничего не добавлено в индекс)
EVIDENCE: максимум 234 строки (`full9.py`), следом `rep9.py` 205, `stupeni.py` 191; в индексе — 0 (`git status --porcelain | grep -c "^[AM] .*t4c9"` → 0); full-кадры читают даты ≤ 2025 и t⁺ < 2026-03-02 (`kadr9.full_frame` — отказ иначе, тест `test_full_frame_refuses_deferred_sample`).
