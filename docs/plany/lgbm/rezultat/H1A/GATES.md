# GATES — лист В2-H1A (h1: объём и диапазон, H1-1/H1-2/H1-3, справочно H1-5), kodir, 04.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`, префикс `PYTHONPATH=.`; `M=models_v2.gl3v.lgbm_h1a`.

## G1 — `--check` rc 0, неизвестный флаг — отказ
CHECK: `python3 -W ignore -m $M --check; echo rc=$?; python3 -W ignore -m $M --nonsense; echo rc=$?`
EXPECT: rc=0 для `--check`; rc=2 для неизвестного флага; ничего не записано
EVIDENCE: `--check: известные ответы, контроль сдвигом, ключи 52 рядов; замечаний: 0` rc=0; `--nonsense` → usage, rc=2 (тест `test_unknown_refused_without_writes`: каталог рядов пуст). ЗАКРЫТ

## G2 — pytest зелёный, мутанты пойманы
CHECK: `python3 -W ignore -m pytest tests/test_gl3v_lgbm_h1a*.py -q`
EXPECT: все тесты passed, 0 failed
EVIDENCE: `61 passed in 3.26s`; мутанты: № 1/№ 164 (сдвиг ±1, `_lead1`, `_shifted`), № 162 (`_incl_d`), окно < 10, ffill (Д4), вечерний бар, бар дня d+1, K < 42, порча баров после d (побитно), лаг 0, сдвиг через границу бумаги, ES-блок в обучении (№ 99), пары по d ≤ D (№ 142), ключ с `date` вместо `tp`, p без +1, граница −5,0 %, шаги ≥ 2022. ЗАКРЫТ

## G3 — база воспроизведена своим проходом
CHECK: `python3 -W ignore -m $M table --base-only`
EXPECT: |М17 dev − 0,278139| ≤ 1e-6
EVIDENCE: `G3: М17 dev своим проходом 0.278139; сохранённый F2f 0.278139; |Δ к 0,278139| = 3.36e-07; max |Δ ln f| = 0.0e+00; OK` (3,36e-07 — округление константы задания до 6 знаков; ряды побитно равны). ЗАКРЫТ

## G4 — граница dev
CHECK: `python3 -W ignore -m $M --check-bounds`
EXPECT: max t⁺ ≤ 2021-12-30; шаги только 2017–2021; бары < 2021-12-31; ни одного бара ≥ 2026-03-02
EVIDENCE: `рядов 52; max t⁺ 2021-12-30; шаги 2017–2021; бары begin < 2021-12-31; отложенная выборка с 2026-03-02 не читается; нарушений: 0`. ЗАКРЫТ

## G5 — таблица 2 × 2 и строка H1-5
CHECK: `python3 -W ignore -m $M table` затем просмотр `docs/plany/lgbm/rezultat/H1A/H1A_DEV.md`
EXPECT: М17 dev, эффект %, годы (5), бумаги из 17, по зёрнам, p DM, p контроля, вердикт по условиям и итог; строка H1-5
EVIDENCE: `H1A_DEV.md`, `H1A_DEV.csv`, `H1A_CTRL.csv` записаны, rc=0; все перечисленные столбцы и строка H1-5 (+0,52 %) есть. ЗАКРЫТ

## G6 — журнал обучений
CHECK: `python3 -W ignore -m $M journal`
EXPECT: 15 × 4 + 100 × 2 = 260 обучений по конфигурациям
EVIDENCE: BASE 15, VOL 15, RNG 15, BOTH 15, CVOL 100, CBOTH 100; `всего обучений: 260`; rc=0. ЗАКРЫТ

## G7 — перекрёстная сверка признака диапазона со складом гибрида
CHECK: `python3 -W ignore -m $M features --crosscheck`
EXPECT: ln xD своего построителя совпадает со складом `C1_m10_tables.r2` на общих днях (допуск 1e-9)
EVIDENCE: `общих дней 31724, max |ln xD − lx| = 4.4e-16, расхождение NaN: 0`. ЗАКРЫТ

Реестр: закрыто 7 из 7; ABANDON нет.
