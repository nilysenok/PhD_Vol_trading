# GATES Ц13б (индекс): столбец `ind_izm`, `c_indeks.py`, `c_dannye.py` — 07.12.2026

Контракт: `C_KONTRAKT_DOP4.md` разделы 2 и 10 (строка Ц13б). Владение: `scripts/diap/c_indeks.py`, `scripts/diap/c_dannye.py`, `tests/diap/test_c_c11_indeks.py`, этот файл.

G1. Новые тесты листа зелёные.
- CHECK: `python3 -m pytest tests/diap/test_c_c11_indeks.py -q`
- EXPECT: все passed, 0 failed
- EVIDENCE: `16 passed in 0.64s` (07.12.2026)

G2. Каждая тема раздела 10 (Т) покрыта тестом.
- CHECK: `python3 -m pytest tests/diap/test_c_c11_indeks.py -q -v`
- EXPECT: тесты по темам, все passed
- EVIDENCE: 16 passed. Темы → тесты: I0 = 100, 99/98 → `test_ind_izm_ruchnoj_primer_m10`; H1 11:00 → 10:50 → `test_ind_izm_h1_bar_1100_beret_bar_1050`; обрыв 12:10 → `test_ind_izm_obryv_indeksa_beret_poslednij_zakrytyj`; нет I0 — NaN → `test_ind_izm_net_I0_nan`; первый бар дня без индекса, вчерашний бар не берётся → `test_ind_izm_pervyj_bar_dnya_bez_indeksa_nol_vchera_ne_beretsya`; порча ≥ T → `test_porcha_indeksa_posle_T_ne_menyaet_stolbec_do_T`; строка 31.12.2021 не читается, фильтр часов → `test_chitat_chasy_10_18_rabochie_dni_i_granica`, `test_ind_izm_na_chitannom_fajle_bez_utrennego_bara`; `proverka` вне ворот — до чтения → `test_chitat_vne_vorot_otkaz_do_chteniya`; подмена файла индекса, другой ключ → `test_podmena_fajla_indeksa_drugoj_klyuch`; хэш `c_indeks.py` в ключе → `test_kluch_zavisit_ot_koda_c_indeks`; без `indeks` столбцы прежние побитно → `test_bez_indeksa_stolbcy_prezhnie_pobitno`; сквозь `zagruzit` и кэш → `test_zagruzit_stolbec_est_sdvig_i_kesh`.

G3. Мутации М: подложены по одной, тест падает, код возвращён.
- CHECK: подмена строки в `c_indeks.py` → `pytest tests/diap/test_c_c11_indeks.py -q` → возврат
- EXPECT: 4 из 4 пойманы; после возврата 16 passed
- EVIDENCE: 4 из 4 пойманы (таблица ниже); после возврата `16 passed`

G4. Прежние тесты не сломаны.
- CHECK: `python3 -m pytest tests/diap -q -k test_c_`
- EXPECT: 0 failed
- EVIDENCE: `954 passed, 1088 deselected in 69.32s` (0 failed). Первый прогон шёл при правках листов в, г в тех же каталогах (NameError в `c_ispolnenie`/`c_posle`, 164 failed, не мои файлы); повтор после их правок — зелёный.

G5. Настоящие данные разработки, один вызов `zagruzit("razrabotka", "M10", kesh=False)` (чтение ≤ 30.12.2021).
- CHECK: `python3 - <<'E'` в памяти (см. ответ), 2 с
- EXPECT: столбец `ind_izm` есть, float64
- EVIDENCE: столбец есть, последний, float64; последний бар 30.12.2021 18:40; баров (17 бумаг) 1 677 489; NaN 44 737 = 2,67 % (бары до 27.08.2014 — нет I0); ровно 0,0 — 1,95 % (первые бары дня без бара индекса); `≤ −0,015` — 66 326 = 3,95 % всех баров (4,06 % среди не-NaN); `≥ +0,015` — 69 084 = 4,12 % (4,23 %); min −9,11 %, max +7,87 %.

G6. Границы размера.
- CHECK: `wc -l scripts/diap/c_indeks.py scripts/diap/c_dannye.py tests/diap/test_c_c11_indeks.py`
- EXPECT: каждый ≤ 500; функции ≤ 60
- EVIDENCE: 61 / 448 / 222 строк; функции ≤ 60 (`sobrat_rynok` ~46)

## Мутации
| № | Мутация | Тест, который упал |
|---|---|---|
| М1 | бар индекса того же начала (`searchsorted(ib, s)` вместо `s − 10 мин`) | 6 упали: `ruchnoj_primer_m10`, `h1_bar_1100…`, `pervyj_bar_dnya…`, `na_chitannom_fajle…`, `porcha_indeksa…`, `zagruzit_stolbec…` |
| М2 | I0 — сегодняшний (`side="right"`) | 4 упали: `ruchnoj_primer_m10`, `net_I0_nan`, `porcha_indeksa…`, `zagruzit_stolbec…` |
| М3 | вчерашний бар как I1 (нет проверки дня) | 2 упали: `ruchnoj_primer_m10`, `pervyj_bar_dnya…` |
| М4 | фильтр часов в чтении убран | 2 упали: `chitat_chasy_10_18…`, `na_chitannom_fajle…` |
