# Гейты Z01 — сверка чтения рядов компонент и общий загрузчик (kodir)
Ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z01_sverka.md`. Гейты записаны до работы; EVIDENCE заполнен 08.12.2026 после прогона.

## G1 — сверка чисел записок (до 6 знака)
CHECK: `python3 -m models_v2.gl3v.gibrid.chtenie --check; echo rc=$?`
EXPECT: таблица «число / записка / по файлам / |Δ| / совпало»; HAR-J — 6 чисел × 2 периода + чтение Б; LightGBM — 6 базовых + строки сравнения + 2 периода; XGBoost — 9 чисел + опора 0.376777/0.656525/0.776789; sha256 входов совпали с записками; во всех строках «да»; rc=0.
EVIDENCE: rc=0; последняя строка вывода: `sha256: 55 файлов, совпали 55; чисел: 82, совпало 82; итог: ВСЕ СОВПАЛО`; строк с «да» — 82; макс. |Δ| = 4.56e-07 (`docs/plany/gibrid/sverka/SVERKA_CHISLA.csv`, SVERKA.md раздел 2). CLOSED.

## G2 — тесты и мутации
CHECK: `python3 -m pytest tests/gl3v_gibrid -q`
EXPECT: все прошли; тесты мутаций (год даты прогноза ↔ год цели; rv ≤ 0 не исключён; среднее по строкам вместо среднего по бумагам) падают на мутанте и проходят на коде.
EVIDENCE: `27 passed in 0.99s`. Реальные мутации исходника (правка, прогон, откат): `metr._god` = год цели → упали test_chtenie_A_po_godu_daty_prognoza, test_chtenie_B_snimaet_cel_posle_2025; `metr._rv_ok` без rv>0 → упали test_rv_nol_i_minus_ischezayut_iz_m17, test_d_t_tolko_obshchie_stroki_i_rv_pozitivnyj; `_po_bumagam` = среднее по строкам → упали test_m17_srednee_po_bumagam, test_d_t_summa_ravna_raznosti_m17_pri_nerovnom_n, test_mutaciya_d_t_srednee_po_strokam_lomaet_tozhdestvo; `chtenie._poteri_iz_ryada` god из tp → упал test_poteri_iz_ryada_izvestnyj_otvet_i_god_po_date. После отката — 27 passed. CLOSED.

## G3 — панели и отчёт
CHECK: `python3 -m models_v2.gl3v.gibrid.panel --build` (и `python3 -m models_v2.gl3v.gibrid.sbor_sverki` для SVERKA.md), затем `ls data/regen/gl3v_gibrid/panel/ | wc -l`
EXPECT: 9 файлов PANEL_{full,T2019,Y2026}_h{1,5,22}.parquet; в SVERKA.md — sha256 входов и панелей, строки, годы, первая/последняя дата прогноза каждого ряда, расхождения ключей и rv, пересчёт QLIKE из f (LightGBM h5 — оба числа).
EVIDENCE: `ls ... | wc -l` → 9; обе команды rc=0; sha256 панелей одинаковы при двух сборках подряд (детерминизм); SVERKA.md: разделы 3 (sha), 4 (покрытие), 5 (ключи/rv/tp), 6 (QLIKE, LightGBM h5: по loss 0.625507042, по f 0.625410038, по зёрнам 0.625507042), 7, 8, 9. CLOSED.

## G4 — повторное использование DM (без второго кода)
CHECK: `grep -n "stat.core\|d_series\|dm_from_d" models_v2/gl3v/gibrid/metr.py`
EXPECT: metr.py использует `models_v2/gl3v/stat/core.py`; сумма d_t = М17(b) − М17(a) (тест).
EVIDENCE: строки 6, 85 (`core.d_series`), 90 (`core.dm_from_d`) metr.py; тест test_d_t_summa_ravna_raznosti_m17_pri_nerovnom_n и test_dm_ispolzuet_gotovyj_core_i_znak — passed; сверка XGB: сумма d_t против HAR-J = 0.104540 / 0.058860 / 0.100354, дат 2325 (SVERKA.md, раздел 2). CLOSED.

## G5 — границы
CHECK: `git status --short`; max(date), max(tp) панелей
EXPECT: вне владения ничего не изменено; дат и целей позже 03.02.2026 в панелях нет (≤ 27.02.2026 допустимо).
EVIDENCE: `git status --short` — только `docs/plany/gibrid/`, `models_v2/gl3v/gibrid/`, `tests/gl3v_gibrid/` (data/ игнорируется git); max(date) = 2026-02-02 (Y2026 h1), max(tp) = 2026-02-03; чужие копии и `.claude/` не изменялись. CLOSED.
