# Гейты Z06, лист Е (К06 — второй уровень) — kodir
Ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z06_krug3.md`, карточка `kartochki/K05_K06_krug3.md`, раздел К06. Гейты записаны 08.12.2026 до работы; EVIDENCE заполнен после прогона.

## G1 — тесты листа, мутации ловятся
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_krug3_e.py -q; echo rc=$?`
EXPECT: rc=0; тесты: известные ответы E1 (против независимой минимизации scipy и против известных коэффициентов на синтетике) и E2 (известный множитель на синтетике); признаки на дату d; «прогноз на дату d не меняется при подмене всех rv с tp > d и признаков с date > d» (синтетика и настоящие ряды, две даты); мутация «в обучение года Y попали строки с tp в году Y» роняет тест утечки; сдвиг к2 на 250 строк бумаги; пустой/нулевой/NaN вход.
EVIDENCE: `21 passed`, rc=0. Мутации правкой исходника (после каждой откат): в обучение года Y строки с tp в году Y (`god` вместо `god - 1`) — 6 failed (в том числе утечка на синтетике, h5 и h22); арифметическое среднее зёрен вместо логарифмов — 1 failed; знак ln f − ln Б — 1 failed; основа Б без g² — 2 failed; сдвиг к2 на 0 строк — 2 failed. Подменой в тесте: признаки следующего дня — тест утечки > 1e-9.

## G2 — `--check`, основа равна кругам 1 и 2
CHECK: `python3 -m models_v2.gl3v.gibrid.krug3_e --check; echo rc=$?`
EXPECT: rc=0; М17 трёх компонент и A2 (full, full без 2022, T2019, h1/h5/h22) равны `krug_1/REZ_A.csv`, `KOMPONENTY.csv` до 1e-9; Б = D1 поверх A2 равна `krug_2/sved/REZ.csv` (full h1 0.3268, h5 0.6130; на h22 D1 пуст, Б = A2); таблицы и ряды пересчитаны и совпали; история 2017–2018 теста 2019 равна full; утечка на настоящих рядах 0.
EVIDENCE: rc=0; все 10 таблиц «совпал»; М17 A2 против REZ_A.csv 1.11e-16, компонент против KOMPONENTY.csv 1.11e-16, Б против D1 круга 2 1.11e-16; история 2018 теста 2019 против full 0.00e+00; утечка h5 / h22: 0.0e+00 / 0.0e+00; «ИТОГ: ВСЁ СОВПАЛО».

## G3 — все варианты карточки в `REZ.csv`
CHECK: `python3 -c "import pandas as pd; r=pd.read_csv('docs/plany/gibrid/krug_3/e/REZ.csv'); print(sorted(r.pravilo.unique()), len(r), sorted(r.period.unique()), sorted(r.h.unique()))"`
EXPECT: правила A2, B, E1, E2, E_sr; 3 горизонта × 3 периода × 5 правил = 45 строк; периоды full, full_bez2022, T2019. Рядом: `ZNACH.csv`, `VKLAD_GOD_MES.csv`, `VAZHNOST.csv`, `KONTROL_K2.csv`, `MNOZHITEL_GOD_MES.csv`, `POPYTKI_e.csv`, `OTKRYTIYA_e.csv` существуют и непусты; ряды E_sr (6 parquet) — в `data/regen/gl3v_gibrid/krug_3/e/`.
EVIDENCE: `['A2', 'B', 'E1', 'E2', 'E_sr'] 45 ['T2019', 'full', 'full_bez2022'] [1, 5, 22]`; REZ 45, ZNACH 9, VKLAD_GOD_MES 351, VAZHNOST 1026, KONTROL_K2 27, MNOZHITEL_GOD_MES 357, POPYTKI_e 54, OTKRYTIYA_e 36 строк; 6 parquet E_sr_{full,T2019}_h{1,5,22} записаны.

## G4 — отчёт из таблиц прогона
CHECK: `python3 -c` — шесть чисел E-ср из `REZ.csv` (4 знака) и число без 2022 встречаются в `OTCHET.md`; планки пересчитаны из таблиц.
EXPECT: все числа найдены; отчёт без чисел, которых нет в таблицах.
EVIDENCE: «не найдены в отчёте: []» — все шесть и три числа без 2022 года E-ср и М17 основы Б из `REZ.csv` (4 знака) есть в `OTCHET.md`; планки пересчитаны `PLANKI.csv` (0: 6 из 6, 1: 0 из 3, 2: 2 из 3, 3: 0 из 6).
