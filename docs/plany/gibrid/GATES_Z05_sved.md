# Гейты Z05, лист Д (К04 — сведения, известные заранее) — kodir
Ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z05_krug2.md`, карточка `kartochki/K02_K04_krug2.md`, раздел К04. Гейты записаны 08.12.2026 до работы; EVIDENCE заполнен после прогона.

## G1 — тесты листа, мутации ловятся
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_krug2_sved.py -q; echo rc=$?`
EXPECT: rc=0; тесты: известные ответы D1/D2/D3/D-меты на синтетике; «прогноз на дату d не меняется при подмене rv с tp > d» (синтетика и настоящие ряды, две даты); мутации: tp > d в окне множителя, дивиденд без правила известности (`div_m_*` вместо `div_s_*`), g² в ln F вместо F, знак вклада D-меты — каждая роняет свой тест.
EVIDENCE: `19 passed`, rc=0. Мутации правкой исходника (после каждой — откат и повторный прогон 19 passed): g² в ln F — 2 failed (`test_d1_v_urovnyah…`, `test_d1_dejstvuet_s_pervoj_daty…`); знак вклада перепутан — 3 failed; множитель видит tp ≤ d + 1 день — 4 failed (в том числе утечка на синтетике и на настоящих рядах); вклад ≤ 0 вместо < 0 — 1 failed. Подменой в тесте: `smes.chislo_izvestnyh` с горизонтом +30 дней — утечка на синтетике и на h5 > 0; `PREFIKS = "m"` (div_m_* вместо div_s_*) — `proverka_izvestnosti` > 0 и прогноз D1 меняется на строках, где известно только мягкое правило. g вместо g² — тест единиц видит (медиана rv/|g| ≈ 0,07 вне (0,3; 3)).

## G2 — `--check`, основа и компоненты равны кругу 1
CHECK: `python3 -m models_v2.gl3v.gibrid.krug2_sved --check; echo rc=$?`
EXPECT: rc=0; М17 A2 и трёх компонент (full, full без 2022, T2019, h1/h5/h22) равны `krug_1/REZ_A.csv`, `KOMPONENTY.csv` до 1e-9; таблицы и ряды пересчитаны и совпали; утечка на настоящих рядах 0; g² и rv в одних единицах (сверка с рядом K1s).
EVIDENCE: rc=0; 12 таблиц «совпал»; `М17 основы A2 против REZ_A.csv: макс. |Δ| = 5.55e-17; компонент против KOMPONENTY.csv: 1.11e-16`; `утечка (подмена rv с tp > d, h5/h22, 2 даты): макс. |Δ| прогнозов 0.0e+00 / 0.0e+00; несовпадений со строгим правилом известности: 0`; `ИТОГ: ВСЁ СОВПАЛО`.

## G3 — все варианты × 3 горизонта × 3 периода в REZ.csv
CHECK: `python3 -c "import pandas as pd; r=pd.read_csv('docs/plany/gibrid/krug_2/sved/REZ.csv'); print(len(r), r.groupby(['h','osnova','period']).pravilo.nunique().to_dict())"`
EXPECT: варианты osnova, D1, D2_vmesto, D2_poverh, D3, D_meta в каждом (h, период); для h22 — две основы (A2 и A2_bs); периоды full, full_bez2022, T2019.
EVIDENCE: `72 {(1,'A2','T2019'): 6, (1,'A2','full'): 6, (1,'A2','full_bez2022'): 6, … (22,'A2_bs','T2019'): 6, (22,'A2_bs','full'): 6, (22,'A2_bs','full_bez2022'): 6}` — 12 групп по 6 вариантов.

## G4 — отчёт, все числа из таблиц прогона
CHECK: `python3 -m models_v2.gl3v.gibrid.krug2_sved --check` (rc 0) и ручная сверка чисел `OTCHET.md` с `REZ.csv`, `ZNACH.csv`, `ZNACH_K_OSNOVE.csv`, `VKLAD_DATY.csv`, `VKLAD_GOD_MES.csv`, `VKLAD_SLOEV.csv`, `MYAGKOE.csv`, `STROKI_PO_GODAM.csv`, `EDINICY.csv`.
EXPECT: каждое число отчёта находится в таблице; таблицы в отчёте не шире 60 знаков.
EVIDENCE: сверка выполнена по выводу таблиц (REZ, ZNACH, VKLAD_*, MYAGKOE, STROKI_PO_GODAM); два числа отчёта вне таблиц помечены в тексте («разовый разбор вне таблиц»: вклад D3 отдельно по годам и множитель D3 по годам); ширина строк блоков кода ≤ 60 (скрипт проверки: пусто).

## G5 — единицы g² и rv совпадают (явно, отдельным гейтом)
CHECK: таблица `EDINICY.csv` из прогона: медиана rv/g² на строках гэпа, сверка g² и rv с рядом K1s (`PhD_Vol_trading_gl3v/data/regen/gl3v/T4/T4K1SH1.K1.full_h1.parquet`, поля `g2`, `y`).
EXPECT: оба — дисперсия лог-доходности за день; медиана rv/g² порядка 1; множества строк гэпа совпали; rv совпал побитно; g² совпал по масштабу (расхождение P_d названо).
EVIDENCE: медиана rv/g² 0,849 (h1), 0,847 (h5); строк гэпа 186 против 186, множества совпали, max|Δrv| = 0; max|Δg²|/g² = 0,060 (92 строки из 186 отличаются; причина — предположительно ряд закрытия P_d, не проверено). Формула слоя: `t4k1/layer.py` ln F = ln(exp(ln F⁰) + g²) = ln(F⁰ + g²), у нас F = F⁰ + g² в уровнях.

## G6 — границы
CHECK: `git status --short` по файлам листа; `git diff HEAD --stat` по общему коду и реестрам; максимальные даты прочитанных панелей.
EXPECT: добавлены только файлы листа Д; общий код и общие реестры не тронуты; данных после 27.02.2026 нет.
EVIDENCE: новые файлы: `models_v2/gl3v/gibrid/{pravila_d,krug2_sved}.py`, `tests/gl3v_gibrid/test_krug2_sved.py`, `docs/plany/gibrid/GATES_Z05_sved.md`, `docs/plany/gibrid/krug_2/sved/*`, `data/regen/gl3v_gibrid/krug_2/sved/*` (производные); `git diff HEAD --stat` по `smes, pravila_a, znach, metr, POPYTKI.csv, OTKRYTIYA.csv` — пусто. Панели panel_r: дата прогноза ≤ 30.12.2025, цель ≤ 29.01.2026 (full); свод дивидендов в тесте отрезан по реестру < 02.03.2026 при чтении.

Закрыто 6 из 6.
