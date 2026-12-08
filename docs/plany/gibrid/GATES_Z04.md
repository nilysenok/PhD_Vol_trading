# Гейты Z04 — расширенная панель: дополнительные ряды, состояние, календари (kodir)
Ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z04_rasshir_panel.md`. Гейты записаны до работы; EVIDENCE заполнен 08.12.2026 после прогона.

## G1 — пересборка и сверка М17 дополнительных рядов
CHECK: `python3 -m models_v2.gl3v.gibrid.rasshir --check; echo rc=$?`
EXPECT: rc=0; таблица «ряд / h / период / число источника / по панели / совпало»; М17 full каждого дополнительного ряда совпал с числом источника до знака источника (4 или 6) либо расхождение названо в отчёте; панели `panel_r` пересобраны побайтно-идентично (sha256 при двух сборках).
EVIDENCE: rc=0; последняя строка: `панелей 12; пересборка побайтно одинакова: True; М17 сверено 35, совпало 35; итог: ВСЁ СОВПАЛО`; таблица — `docs/plany/gibrid/rasshir/SVERKA_M17_R.csv` и RASSHIR.md, раздел 2. Первый прогон выявил одно расхождение: HAR-C h22 из источника был сырым (0,8816 против 0,7231) — КЛ1 применена кодом выпуска `kal.pit.factor` (0,723096), отступление записано. CLOSED.

## G2 — тесты и мутации
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_rasshir*.py -q`
EXPECT: все прошли; три мутации ловятся (признак состояния сдвинут на +1 день; дивиденд по дате отсечки без правила известности; заседание без `known_from`).
EVIDENCE: `35 passed`; вся папка `tests/gl3v_gibrid` — `98 passed`. Реальные мутации исходника (правка, прогон, откат): `rasshir_sostoyanie.priznaki` сдвиг на +1 день → упало 5 тестов (в т. ч. test_priznaki_ne_zavisyat_ot_dannyh_posle_d, test_izvestnyj_otvet_urovnya_i_ranga); `rasshir_kalendar._dostupno` без правила известности → упали test_strogoe_pozzhe_myagkogo, test_mutaciya_dividend_po_date_otsechki_bez_pravila_izvestnosti, test_dividendy_ne_zavisyat_ot_sobytij_izvestnyh_pozzhe_d; `zasedaniya` без `known_from` → упало 4 теста (test_mutaciya_zasedanie_bez_known_from, test_vneplanovoe_ne_vidno_vpered, …). После отката — 35 passed. CLOSED.

## G3 — проверка сдвига (Д1) каждого нового столбца
CHECK: `RASSHIR.md`, раздел 1; тест подмены данных после d для состояния и календарей (`--check`, строка «подмена данных после d»).
EXPECT: у каждого нового столбца строка: корреляция при сдвигах −2…+1, сдвиг максимума, вердикт; столбцов с утечкой нет либо они исключены и перечислены.
EVIDENCE: `SDVIG_R.csv` — 200 строк (панель × h × столбец): «ок» 94, «плоский профиль» 7, «замечание: максимум назад» 3 (не утечка), «п/п» 96 (календари и события — проверка подменой), «утечка?» 0. Подмена данных после D = 30.06.2020: состояние 0, дивиденды строгое 0, мягкое 0, ставка 0 различий. Столбцов с утечкой нет, исключённых нет. CLOSED.

## G4 — панели записаны
CHECK: `ls data/regen/gl3v_gibrid/panel_r/ | wc -l`; sha256 в `RASSHIR.md`
EXPECT: 12 файлов `PANEL_R_{full,T2019,Y2026,PRED2017}_h{1,5,22}.parquet`, ключ `ticker, date` уникален, sha256 каждого — в отчёте.
EVIDENCE: `ls ... | wc -l` → 12; ключи уникальны, базовые столбцы равны панелям Z01 (test_zapisannye_paneli_klyuch_i_granica, 9 параметров); sha256 — `SHA_PANELEJ_R.csv` и RASSHIR.md, раздел 4. CLOSED.

## G5 — границы
CHECK: `git status --short`; max(date), max(tp) панелей; охрана дат в загрузчике (`test_ohrana_dat`)
EXPECT: правки только во владении (`rasshir*.py`, `test_rasshir*.py`, `panel_r/`, `docs/plany/gibrid/rasshir/`, этот файл); дат и целей позже 27.02.2026 нет; чужие файлы Z03 не тронуты.
EVIDENCE: `git status` — новые файлы только из списка владения; max(date) = 2026-02-02, max(tp) = 2026-02-03; `smes.py`, `pravila_a.py`, `znach.py`, `potolki.py`, `krug1.py`, `krug_1/` не тронуты, общий код (`chtenie`, `panel`, `metr`, `puti`) не менялся. CLOSED.

Закрыто 5 из 5.
