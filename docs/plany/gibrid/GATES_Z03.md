# Гейты Z03 — круг 1, направление А: смеси шагом вперёд и разбор потолков (kodir)
Ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z03_osnova.md`; карточка `kartochki/K01_osnova.md` (не менять). Гейты записаны до работы (08.12.2026); EVIDENCE заполнен после прогона.

## G1 — тесты и мутации
CHECK: `python3 -m pytest tests/gl3v_gibrid -q`
EXPECT: все прошли; тест «веса на дату d не меняются при подмене всех rv с tp > d» проходит; мутации (а) в окно весов попала строка с tp > d, (б) вес по текущему дню, (в) лаг Ньюи — Уэста = 0, (г) М17 по строкам вместо по бумагам — каждая ловится (тест на мутанте падает); реальные мутации исходника (правка → прогон → откат) дают падение названных тестов.
EVIDENCE: `98 passed in 3.57s` (в каталоге есть и тесты Z04; мои — test_smes 15, test_pravila_a 10, test_znach 11 = 36 passed). Тест утечки — `test_vesa_na_datu_d_ne_menyayutsya_pri_podmene_rv_s_tp_bolshe_d` (passed). Мутации в тестах (monkeypatch, `pytest.raises(AssertionError)`): test_mutaciya_a…, test_mutaciya_b…, test_mutaciya_v…, test_mutaciya_g… — passed (мутант ломает инвариант). Реальные правки исходника: (а) `smes.chislo_izvestnyh`: `d + 10 дней` → упали test_izvestno_tp_le_d, test_chislo_izvestnyh_v_ryade_po_brute_force, test_a3_protiv_nezavisimogo_etalona, test_vesa_na_datu_d_ne_menyayutsya… (4 failed); (б) `okno_srednie`: k + 1 → упали test_a3_protiv_nezavisimogo_etalona, test_vesa_na_datu_d_ne_menyayutsya… (2 failed); (в) `znach.lag_nw` → 0: упали test_lag_karto4ki_izvestnye_znacheniya, test_dm_protiv_nezavisimogo_etalona, test_dm_lag_menyaet_otvet_pri_avtokorrelyacii (3 failed); (г) `smes.po_bumagam` по строкам: упал test_m17_po_bumagam_a_ne_po_strokam (1 failed). После отката каждой правки — 63 passed. CLOSED.

## G2 — прогон и сверка
CHECK: `python3 -m models_v2.gl3v.gibrid.krug1 --check; echo rc=$?`
EXPECT: rc=0; М17 компонент на панелях равны SVERKA.md раздел 7 (0.482459 / 0.359757 / 0.377919 …); пересчёт таблиц и рядов совпал с записанными; проверка утечки на настоящих рядах — различий 0.
EVIDENCE: rc=0; все 7 таблиц и 12 рядов parquet «совпал»; реестры «ок»; `М17 компонент против SVERKA: макс. |Δ| = 4.89e-10` (KOMPONENTY.csv: HAR-J h1 0.482459, LightGBM 0.359757, XGBoost 0.377919 …); история 2017–2018 теста 2019 против full Δ = 0; утечка (h22, 2 даты): веса 0, прогнозы 0, выбор меты 0; `ИТОГ: ВСЁ СОВПАЛО`. Независимый пересчёт М17 A-меты и A2 из рядов parquet — Δ 5.6e-17. CLOSED.

## G3 — таблицы и реестры
CHECK: python: число строк `REZ_A.csv` и состав правил; `POPYTKI.csv`, `OTKRYTIYA.csv` существуют; `ls docs/plany/gibrid/krug_1 data/regen/gl3v_gibrid/krug_1`
EXPECT: REZ_A — (30 правил + A_meta) × 3 горизонта × 3 периода = 279 строк; ZNACH_A, VESA_A_meta, POTOLKI, VKLAD_GOD_MES, KORR_OSHIBOK, ряды A_meta и A2 есть; реестры дописаны (круг 1).
EVIDENCE: REZ_A 279 строк, 31 правило, по 31 строке на (h, период); ZNACH_A 18, VESA_A_meta 360, POTOLKI 36, VKLAD_GOD_MES 1755, KORR_OSHIBOK 90, KOMPONENTY 27; ряды: A_meta и A2 × {full, T2019} × h = 12 parquet; POPYTKI.csv 315 строк, OTKRYTIYA.csv 222 строки (круг 1). CLOSED.

## G4 — отчёт
CHECK: `wc -l docs/plany/gibrid/krug_1/OTCHET_K1.md`; сверка чисел отчёта с таблицами (скрипт в папке сессии)
EXPECT: отчёт написан; шесть чисел A-меты, p против HAR-J, потолки — из таблиц прогона; таблицы в отчёте не шире 60 знаков.
EVIDENCE: отчёт написан; сверка: все числа вида 0.dddddd / 0.dddd / 0.ddd отчёта найдены в таблицах (список ненайденных пуст); макс. ширина строки в блоках таблиц 59. Исключение, помеченное в отчёте: разовый разбор января 2022 года (вне таблиц). CLOSED.

## G5 — границы
CHECK: `git status --short`; max(date) и max(tp) использованных панелей/рядов
EXPECT: изменено только во владении Z03 (и файлы Z04 другого агента не тронуты); данных позже 27.02.2026 не читалось; коммита нет.
EVIDENCE: `git status --short`: изменённых отслеживаемых файлов нет; новые — только файлы владения Z03 (чужие `rasshir*` — Z04, не тронуты); общий код chtenie/panel/metr/puti не менялся. Ряды: max(date) 2025-12-30, max(tp) 2026-01-29; панели Y2026 не читались. Коммита нет. Оговорка: стоп-хук после правок запускает `tests/test_gl3v_fx4_znach.py` — 2 теста падают (в копии нет данных архива, ValueError «Zero files found in ZIP file»); не чинил и не подменял. CLOSED.
