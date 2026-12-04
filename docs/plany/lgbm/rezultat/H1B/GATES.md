# GATES — лист В3-H1B (LightGBM h1: TR поверх цепочки, контроль (е) для диапазона), kodir, 04.12.2026

Объявлено до счёта (не двигать после):
- TR-версии: определение `T3c10.TR` (`t3c10/fit.py::fit_step`, refit=True); калибровка TR-ряда — правило (24) на собственном ряде по `T3c10.CALS` (K1p, KL1…KL6b), как у `T3c10.TR`; ничего не перебирается вручную.
- Версии без TR — готовые ряды листа H1A (K1p). H1-5 — по карточке: F_TR с K1p, вес ½.
- Эффект — геометрическое среднее зёрен против F2f (как H1A, `metrics.compare`); пороги: слагаемое 0,5 %, добавка TR 0,3 %, ворота 1,5 %; (ж): TR лучше своей цепочки и в 2020 году не хуже −1,5 % к ней.

## G1 — `--check` rc 0
CHECK: python3 -m models_v2.gl3v.lgbm_h1b --check
EXPECT: rc 0, замечаний 0
EVIDENCE: «--check: границы TR, PIT-поправка, лаги контроля, ключи 29 рядов; замечаний: 0», rc 0 (11:5x, после счёта)

## G2 — тесты зелёные, мутанты пойманы
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h1b*.py -q
EXPECT: all passed
EVIDENCE: «44 passed». Мутанты пойманы тестами: год Y в финальной модели (`test_mutant_year_y_in_final_training_caught`, `test_real_fit_step_…_mutant_does` — отказ внутри `fit_step`); пары по d ≤ D (`test_mutant_pairs_by_date_instead_of_t_plus_caught`); блок остановки в первой модели (№ 99) и финальная без последних пар (№ 100); поправка по d вместо t⁺ и по всей выборке (`test_pit_check_…`); подмена `make_split` в `fit_steps` (DevError); отказ шагов ≥ 2022; ключ ряда по каждому входу и коду; TR с лагом; границы bounds (t⁺ 2022, шаг 2022, дата строки после 2021-12-30, t⁺ обучения TR после 2021-12-30); (ж), порог 0,3 %, знак добавки, ансамбль ½ (мутант «вес TR = 1»), выбор цепочки

## G3 — `T3c10.TR` воспроизведён своим проходом без признаков (допуск 1e-6 по М17 dev)
CHECK: python3 -m models_v2.gl3v.lgbm_h1b table --repro
EXPECT: |М17(KL1) − 0,27628813338| ≤ 1e-6, выбор (24) = KL1
EVIDENCE: «G3: М17 dev T3c10.TR (КЛ1) своим проходом 0.2762881334; записано 0.2762881334; |Δ| = 0.00e+00; выбор (24) KL1; max |Δ ln f| 0.0e+00, ES 0.0e+00; OK» — побитно, rc 0

## G4 — max t⁺ ≤ 2021-12-30, моделей шага ≥ 2022 нет
CHECK: python3 -m models_v2.gl3v.lgbm_h1b --check-bounds
EXPECT: rc 0
EVIDENCE: «рядов 29; max t⁺ 2021-12-30; шаги 2017–2021; отложенная выборка с 2026-03-02 не читается; нарушений: 0», rc 0

## G5 — H1B_DEV.md: строки «+ оба», «+ оба + TR», «+ объём», «+ объём + TR», «+ диапазон (контроль е)», H1-5
CHECK: python3 -m models_v2.gl3v.lgbm_h1b table
EXPECT: файл есть, 6 строк (+ вторая строка H1-5), все поля заполнены
EVIDENCE: `docs/plany/lgbm/rezultat/H1B/H1B_DEV.md` (+ `H1B_DEV.csv`, `H1B_CTRL.csv`, `H1B_CAL.csv`): 7 строк, rc 0

## G6 — журнал обучений 145 (repro 15 + оба+TR 15 + объём+TR 15 + контроль 100)
CHECK: python3 -m models_v2.gl3v.lgbm_h1b journal
EXPECT: 145
EVIDENCE: BOTHTR 15, CRNG 100, REPRO 15, VOLTR 15; «всего обучений: 145», rc 0

## G7 — full не читался: ни одной строки t⁺ > 2021-12-31, ни одного бара позже 2021-12-30
CHECK: python3 -m models_v2.gl3v.lgbm_h1b --check-bounds (+ проверка рядов); код листа не читает бары (признаки H1A только чтение), панель — `data.load("dev")`
EXPECT: нарушений 0
EVIDENCE: см. G4: нарушений 0; код листа H1A не изменён (`walk.code_sha` 78045919… = ключ рядов H1A)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
