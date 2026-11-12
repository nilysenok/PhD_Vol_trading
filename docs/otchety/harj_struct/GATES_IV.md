# GATES_IV — гейты листов реализации пилота IV (`S_IV_SPEC.md` разд. 11), объявлены архитектором 13.11.2026 до счёта

Закрываются исполнителями листов (кодер — гейты своего листа; тестировщик — свои тесты с мутациями `S_IV_SPEC.md` разд. 11 в копии); дирижёр перезапускает CHECK перед слиянием (`polnota.md` п. 14). EVIDENCE до запуска — `pending`. Все CHECK — только чтение, кроме явно названных команд записи (IV-SYN `--write`, IV-REG `--register`, IV-RUN `--run`, IV-EVAL `--write`, IV-DOC `--write`).
Боевой путь (№ 182 в): каждый `--check-*` прохода вызывает `iv_walk.walk`, а не внутренние функции. Проверка отчёта сверяет вердикты с Δ и p (№ 182 б).

## Лист IV-DATA

## D.G1 — признаки φ на 2198 датах, F0 = `rck.F` побитно, только чтение
CHECK: python3 -W ignore -m models_v2.s18.iv_data --check
EXPECT: 2198 строк; d = `rck.d` побитно; F0 = `rck.F` побитно; φ1…φ4 конечны; печать мин/медиана/макс каждого признака; выходы и входы до и после равны (sha256); код 0
EVIDENCE: pending

## D.G2 — PIT признаков: порча данных дней > d не меняет φ дня d; мутация IV-M3 ловится
CHECK: python3 -W ignore -m models_v2.s18.iv_data --check-pit
EXPECT: порча `feat` сессий > d, `rck` строк > d, `w5g` строк > d — φ дня d побитно тот же (3 случайные даты); сдвиг строки на +1 день меняет φ (детектор срабатывает); код 0
EVIDENCE: pending

## D.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_iv_data*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист IV-MODEL

## M.G1 — вложение: θ = 0 ⇒ IV = IV-C побитно; β = 0 ⇒ IV-L = IV-C (10⁻¹⁴); a = θ = 0 ⇒ F = F0 побитно
CHECK: python3 -W ignore -m models_v2.s18.iv_model --check-nest
EXPECT: «nest ok», код 0; IV-C = F0·mean_T(y) в закрытой форме (10⁻¹⁴)
EVIDENCE: pending

## M.G2 — u > 0: на всех обучающих парах после каждого шага Ньютона; выпуск u < 0,25 → 0,25 со счётчиком; мутация IV-M1 ловится
CHECK: python3 -W ignore -m models_v2.s18.iv_model --check-feas
EXPECT: синтетика с экстремальными φ: min u_T > 0 на каждом шаге; guard = числу дней с u < 0,25; мутант без проверки шага даёт u ≤ 0 или NaN и ловится; код 0
EVIDENCE: pending

## M.G3 — градиент и выпуклость; a не штрафуется (IV-M6)
CHECK: python3 -W ignore -m models_v2.s18.iv_model --check-grad
EXPECT: аналитический градиент против центральных разностей ≤ 10⁻⁷ отн. (5 точек, обе связи); гессиан положительно определён; ∂штраф/∂a = 0; известный ответ: при φ ⊥ y и λ → ∞ решение = IV-C; код 0
EVIDENCE: pending

## M.G4 — тесты листа
CHECK: python3 -m pytest tests/test_s18_iv_model*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист IV-SYN (до регистрации; реальная RV t⁺ не читается)

## Y.G1 — проход: включение 2020-08-03, 75 активных месяцев; правило = логика `r_walk.decide`; IV-M13 ловится
CHECK: python3 -W ignore -m models_v2.s18.iv_walk --check
EXPECT: на синтетической y: 75 активных месяцев с 2020-08-03; λ* ∈ {0; 1; 0,3; 0,1}; θ ≡ 0 ⇔ λ* = 0 (кроме IVF); `iv_walk.decide` = `r_walk.decide` на сетке `r_loss.GRID` для 1000 случайных G; выходы до и после равны; код 0
EVIDENCE: pending

## Y.G2 — PIT прохода боевым путём: порча y пар с t⁺ > D, φ дней > D не меняет a, θ, λ*, w, прогноз месяца D; IV-M2, IV-M4, IV-M10 ловятся
CHECK: python3 -W ignore -m models_v2.s18.iv_walk --check-pit
EXPECT: 3 случайных активных месяца × 5 видов — побитно; порча y пар V_b не меняет θ̂_{λ,b}; мутанты «закрыто + 1», «T_b ∋ V_b», «стандартизация по всей выборке» дают расхождение; код 0
EVIDENCE: pending

## Y.G3 — контроль S-IVP: переставлен только φ обучения внутри года пула; Y, F0 и φ выпуска не тронуты; IV-M7, IV-M11 ловятся
CHECK: python3 -W ignore -m models_v2.s18.iv_walk --check-ctl
EXPECT: множество строк пула и мультимножество φ внутри каждого года пула сохранены; y, F0 побитно; φ дней выпуска = реальным; перестановка воспроизводима по seed; мутанты «переставлен Y», «перестановка за пределами пула», «выпуск по переставленным φ» ловятся; код 0
EVIDENCE: pending

## Y.G4 — синтетические контроли разд. 6 на реальных φ и F0; ключ `S.IV.SYN` = таблице `S_IV_SYN.csv`; допуск (а), (в) выведен кодом с константами спецификации
CHECK: python3 -W ignore -m models_v2.s18.iv_syn --check
EXPECT: min u* ≥ 0,3 (печать); (а) share(S-IV) ≥ 0,15, Δ(S-IV − S-IVC) < 0, Δ(S-IV − S-IVP) < 0; (в) Δ(S-IV − S-IVC) ≥ −0,15 %, Δ(S-IVP − S-IVC) ≥ −0,15 %; (б), реальный, стресс, абляции — напечатаны со статусом «диагностика»; статус допуска = ключу; выходы до и после равны; код 0 (код 0 означает согласованность, а не прохождение допуска)
EVIDENCE: pending

## Y.G5 — тесты листа
CHECK: python3 -m pytest tests/test_s18_iv_walk*.py tests/test_s18_iv_syn*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист IV-REG/RUN

## R.G1 — реестр: 5 строк по id, одна `registered_at` после `S.IV.SYN` и раньше mtime любого `IV/*.parquet`; N из `S.IV.registered`; IV-M14 ловится
CHECK: python3 -W ignore -m models_v2.s18.iv_reg --check
EXPECT: строки S-IV, S-IVC, S-IVL, S-IVP, S-IVF (по id, не по позиции); статус соответствует `S.IV.SYN`; N = n_base + 5 (873 при базе 868) или n_base при непройденном допуске; прежняя часть реестра — по prior_sha256; код 0
EVIDENCE: pending

## R.G2 — прогон: 5 рядов, 2198 дат, вложение до включения
CHECK: python3 -W ignore -m models_v2.s18.iv_run --check
EXPECT: d, t_plus, rv = `rck.parquet` побитно; до 2020-08-03 F = `rck.F` побитно у всех рядов; у S-IV в месяцах λ* = 0 F = S-IVC побитно; guard и min u в колонках; выходы до и после равны; код 0
EVIDENCE: pending

## R.G3 — PIT на реальном проходе (боевой путь, после регистрации)
CHECK: python3 -W ignore -m models_v2.s18.iv_run --check-pit
EXPECT: порча RV пар t⁺ > D не меняет a, θ, λ*, прогноз месяца D (3 случайных активных месяца, 5 рядов); код 0
EVIDENCE: pending

## R.G4 — тесты листа
CHECK: python3 -m pytest tests/test_s18_iv_reg*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист IV-EVAL

## E.G1 — оценка: QLIKE на 2198 датах без обрезки; Холм N из `S.IV.registered`, m = 10; H-IV1…H-IV3, наборы А/Б, IV-DEC выведены из таблиц; IV-M8, IV-M9 ловятся
CHECK: python3 -W ignore -m models_v2.s18.iv_eval --check
EXPECT: QLIKE = `v4_ntp_state.qlike`; множество дат = `rck.parquet`; Σ вкладов лет = Δ (10⁻¹²); NW-8; B = 10 000; N 873 / 3451 (или своё из ключа); константы 0,415 / 0,50 / 1,00 / 0; K = 22; ключ `S.IV.eval` записан раньше таблиц с p; выходы до и после равны; код 0
EVIDENCE: pending

## E.G2 — тесты листа
CHECK: python3 -m pytest tests/test_s18_iv_eval*.py -q
EXPECT: все прошли
EVIDENCE: pending

## Лист IV-DOC

## O.G1 — отчёт: числа = таблицам; вердикты сверены с Δ и p; первая строка — пометка разд. 7.4; IV-M15 ловится
CHECK: python3 -W ignore -m models_v2.s18.iv_doc --check
EXPECT: числа отчёта = таблицам; у каждой таблицы границы дат и n; «лучше» только при Δ < 0, «подтверждено» только при p Холма < 0,05 и p SPA < 0,05; при IV-DEC-0 — только раздел допуска; код 0
EVIDENCE: pending

## O.G2 — тесты листа
CHECK: python3 -m pytest tests/test_s18_iv_doc*.py -q
EXPECT: все прошли
EVIDENCE: pending

Закрыто 0 из 20 (до реализации).
