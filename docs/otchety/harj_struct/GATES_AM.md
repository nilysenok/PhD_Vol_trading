# GATES_AM — гейты листов реализации пилота К2 (`S_AM_SPEC.md` разд. 10), объявлены архитектором 13.11.2026 до счёта

Закрывают исполнители листов: кодер — гейты своего листа; тестировщик — свои тесты с мутациями AM-M1…AM-M16 (`S_AM_SPEC.md` разд. 10), в копии. Дирижёр перезапускает CHECK перед слиянием (`polnota.md` п. 14). EVIDENCE до запуска — `pending`.
Все CHECK только читают, кроме явно названных команд записи: AM-DATA `--write`, AM-FEAT `--write`, AM-SYN `--write`, AM-REG `--register`, AM-RUN `--run`, AM-EVAL `--write`, AM-DOC `--write`. Каждый `--check*` печатает sha256 своих выходов до и после; различие — FAIL (AM-M8).
Боевой путь (№ 182 в): проверки прохода вызывают `am_walk.walk`, проверки признаков — `am_feat.build`, а не внутренние функции. Проверка отчёта сверяет вердикты с Δ и p (№ 182 б).

## Лист AM-DATA

## D.G1 — часы активности на 3124 сессиях; числа совпадают с аудитом; только чтение
CHECK: python3 -W ignore -m models_v2.s18.am_data --check
EXPECT: 3124 сессии; U1 вне [0,9; 1,1] — 0 дней; v > 0 везде; r₀ = 2016-06-03; среднее a 0,995 (2874 сессии), обрезано 65 снизу и 18 сверху (`AM_AUDIT.md` разд. 3.2, до 10⁻⁹); RV, BV, J не читаются (AST: нет `build_daily`, нет столбца `rv`); выходы до и после равны; код 0
EVIDENCE: pending

## D.G2 — PIT: порча баров после d 18:40 не меняет a_r, N_r, q_r при r ≤ d; мутации AM-M1, AM-M2, AM-M11 (q) ловятся
CHECK: python3 -W ignore -m models_v2.s18.am_data --check-pit
EXPECT: 5 случайных d (seed 0): a, N, q, a_shift при r ≤ d побитно те же; мутант «v_{d+1} в a_d» и мутант «норма по всей выборке» дают отличие (детектор срабатывает); код 0
EVIDENCE: pending

## D.G3 — S-AMP: a_shift_r = a_{r−252} только из прошлого, без переноса; мутация AM-M4 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_data --check-shift
EXPECT: a_shift_r = a_{r−252} побитно при r ≥ r₀, = 1 при r < r₀; распределение a_shift на [r₀; конец] = распределение a на [r₀ − 252; конец − 252]; мутант `np.roll` и мутант «сдвиг −252» ловятся; код 0
EVIDENCE: pending

## D.G4 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_data*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист AM-FEAT

## F.G1 — вложение: признаки S-AMT = `CM/feat.parquet` (≤ 10⁻¹³ отн., маска NaN та же); S-AM при a ≡ 1 = S-AMT побитно; мутация AM-M3 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_feat --check-nest
EXPECT: max отн. по колонкам c_w, c_m, p_w, p_m, u_m, sc, sp, su, Hc, Hp ≤ 1e-13 на 3124 сессиях; маски NaN равны; build("AM") с a := 1 побитно = build("AMT"); мутант «граница L − τ − 1» ловится; выходы до и после равны; код 0
EVIDENCE: pending

## F.G2 — окно активности: известный ответ, усечение сегментом 2022, возраст без оборота самой сессии; мутации AM-M9, AM-M10 ловятся
CHECK: python3 -W ignore -m models_v2.s18.am_feat --check-window
EXPECT: синтетика a = (2, 0,5, 1, …) — X^A и span по формуле разд. 1.2 `AM_AUDIT.md` (ручной расчёт, 1e-15); на реальном ряду 34 даты D_M с усечённым окном 22 (2022-04-29…2022-06-22), 0 — у окна 5; медиана span22 на D_M = 24; мутанты «склейка через 2022» и «τ с a_s» ловятся; код 0
EVIDENCE: pending

## F.G3 — PIT признаков: порча C_sessions сессий > d и баров после d 18:40 не меняет признаки и Ĥ дня d; мутация AM-M1 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_feat --check-pit
EXPECT: 5 случайных d из D_M (seed 0), виды AM и AMP — побитно те же; мутант «a_{d+1} в окне дня d» ловится; код 0
EVIDENCE: pending

## F.G4 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_feat*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист AM-MODEL

## M.G1 — CKQ: θ_q = 0 ⇒ ln C = C-K побитно; при q ≡ 0 подгонка ≈ C-K (θ₁…₆ ≤ 1e-6); мутация AM-M11 (вложение) ловится
CHECK: python3 -W ignore -m models_v2.s18.am_model --check-nest
EXPECT: «nest ok»; 5 случайных месяцев пула; код 0
EVIDENCE: pending

## M.G2 — градиент autograd = численный (центральные разности, 1e-6 отн.) по всем 7 параметрам
CHECK: python3 -W ignore -m models_v2.s18.am_model --check-grad
EXPECT: max отн. расхождение ≤ 1e-6; код 0
EVIDENCE: pending

## M.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_model*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист AM-SYN

## Y.G1 — проход 4 рядов совпадает с протоколом R: месяцы, пулы, блоки, правило = `r_walk`; только чтение
CHECK: python3 -W ignore -m models_v2.s18.am_walk --check
EXPECT: 106 переоценок; 75 активных месяцев с 2020-08-03; `decide` и `blocks` — функции `r_walk` (идентичность объектов); на синтетической Y «нулевой», r = 0: n_train равны у S-AM, S-AMT, S-AMX, S-AMP в каждом месяце; выходы до и после равны; код 0
EVIDENCE: pending

## Y.G2 — PIT прохода боевым путём: порча Y пар с t⁺ > D не меняет θ и прогноз месяца D; мутации AM-M6, AM-M14, AM-M16 ловятся
CHECK: python3 -W ignore -m models_v2.s18.am_walk --check-pit
EXPECT: 3 случайных месяца (seed 0), все 4 ряда, через `am_walk.walk`; мутант «закрыто + 1» ловится; мутант «проверка через fit_month минуя walk» ловится; мутант «NaN до r₀ у S-AMP» ловится по n_train; код 0
EVIDENCE: pending

## Y.G3 — синтетика не читает реальную RV; Z = `iv_syn.noise` с SeedSequence([20261113, 268, r]); мутация AM-M15 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_syn --check-iso
EXPECT: замена `rv` окна M на NaN до вызова — выходы синтетики побитно те же; Z повторов r = 0, 1 побитно = `iv_syn.noise(default_rng(SeedSequence([20261113, 268, r])), 2198, "cal")`; мутант «слои над реальной rv» ловится; код 0
EVIDENCE: pending

## Y.G4 — допуск записан по правилу разд. 5 до регистрации; k выбран по g_s до прохода
CHECK: python3 -W ignore -m models_v2.s18.am_syn --check
EXPECT: `S_AM_SYN.csv` и ключ `S.AM.SYN` согласованы; g_s по сетке k {0; 0,5; 1; 2; 3} и выбранный k печатаются и равны пересчёту; adm (а), (в) выведены из средних по 8 повторам с порогами 0,15 и −0,15 %; выходы до и после равны; код 0
EVIDENCE: pending

## Y.G5 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_walk*.py tests/test_s18_am_syn*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист AM-REG/RUN

## R.G1 — реестр: 4 строки одной меткой после `S.AM.SYN` и до любого `AM/{am,amt,amx,amp}.parquet`; мутация AM-M12 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_reg --check
EXPECT: строки S-AM, S-AMT, S-AMX, S-AMP; `S.AM.registered`: n = 877, n_wide = 3459 (или текущее + 4 / + 8, если база выросла), rows = 4, syn, spec_sha256 = sha `S_AM_SPEC.md`; registered_at раньше mtime всех выходов AM; код 0
EVIDENCE: pending

## R.G2 — S-RCK не изменён; S-AMT ≡ S-RCK; мутация AM-M5 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_run --check-nest
EXPECT: sha256 `rck.parquet` = 97d6fff21834f09e…; S-AMT против rck: λ*, w строго равны во всех 106 месяцах, F, C, π ≤ 1e-8 отн.; до 2020-08-03 все 4 ряда = rck.F побитно; код 0. Провал — стоп листа и разбор до причины
EVIDENCE: pending

## R.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_reg*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист AM-EVAL

## E.G1 — оценка по разд. 6: даты, Холм своего ключа, ключ до таблиц с p; мутации AM-M7, AM-M8 ловятся
CHECK: python3 -W ignore -m models_v2.s18.am_eval --check
EXPECT: d, t_plus, rv всех рядов = rck побитно; Σ вкладов лет = Δ (1e-12); NW-8; B = 10 000; Холм N = 877 / 3459 из `S.AM.registered`, m = 10; `S.AM.eval` записан раньше таблиц с p; AM-DEC выведен по порядку разд. 6.6; DX-LVL и разд. 6.4 посчитаны; выходы до и после равны; код 0
EVIDENCE: pending

## E.G2 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_eval*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист AM-DOC

## O.G1 — отчёт из таблиц; вердикты и ответ «помогла ли скорость памяти» сверены с Δ, p и AM-DEC; мутация AM-M13 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_doc --check
EXPECT: первая строка — пометка разд. 6.5; вторая — ответ, «да» только при AM-DEC-1; каждое число отчёта = таблице; подменённое число, «лучше» при Δ ≥ 0, «подтверждено» при p ≥ 0,05 ловятся; код 0
EVIDENCE: pending

## O.G2 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_doc*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Интеграционные гейты ветки
## I.G1 — сохранённые ряды и реестр прежних этапов не изменены
CHECK: shasum -a 256 data/regen/harj_struct/R/rck.parquet data/regen/harj_struct/CM/feat.parquet data/regen/harj_struct/RD/rcd.parquet data/regen/harj_x1/W5/w5g.parquet
EXPECT: 97d6fff21834f09e…, e31691e0d0dfff1f…, 88b6b8e2e25fc3dc…, 0ae40e1bcc7691e1…; строки ALL_TRIALS до S-AM — без изменений (префикс файла = prior_sha256 ключа `S.AM.registered`)
EVIDENCE: pending

## I.G2 — входы спецификации не изменились к моменту счёта
CHECK: python3 -W ignore -m models_v2.s18.am_spec_chk --sha
EXPECT: «--sha: ok», код 0
EVIDENCE: pending

## Реестр
закрыто 0 из 25; ABANDON: 0; pending: 25
