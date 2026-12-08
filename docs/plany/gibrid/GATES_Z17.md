# Гейты Z17 — пакет Г7п: правки по замечаниям независимого проверяющего — kodir
Ветка `gl3-v-gibrid`. Задание `zadaniya/Z17_paket_pravki.md` (08.12.2026). Гейты записаны до работы; EVIDENCE — после прогона (08.12.2026). Коммита нет. Блоков владельца напрямую нет.

## G1 — тесты пакета, включая новые (падающие до правки: п. 1, 2, 3, 5, 6)
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_paket*.py -q; echo rc=$?`
EXPECT: rc=0; новые тесты: `TABL_3_7` — статистика и p одного теста в соседних столбцах (обычный и HLN); `pervyj_vse` — по всем рядам пула горизонта (известный ответ: ряд пула вне восьми, лучший гибрида, отнимает все первые места); LSTM и HAR-J (точная) в `POPARNO` и `TABL_3_7`; срез «05.01–03.02.2026» в `PO_BUMAGAM`; `reshenie` на h5 «по допуску …», не «по уровню»; подписи срезов `PERIOD_2026`.
EVIDENCE: до правки `test_paket_z17.py`: 9 failed, 1 passed (хук после записи теста; причины — нет столбца «DM (обычный)», гибрид первый у 17 вместо 0 бумаг, нет `m17_po_ryadam`, нет среза `y2026`, `reshenie` = «по уровню» при максимуме на k = −2, подпись «(число периода)» на всех срезах). После правки: `53 passed in 23.97s` (`test_paket.py` 17, `test_paket_vesa.py` 13, `test_paket_g7p.py` 13, новый `test_paket_z17.py` 10), rc=0.

## G2 — пересборка пакета Г7п и `--check`
CHECK: `python3 -m models_v2.gl3v.gibrid.paket --ryady data/regen/gl3v_gibrid/krug_7 --imya G7p --ryady2026 data/regen/gl3v_gibrid/krug_7` (пересборка), затем та же команда с `--check`; `echo rc=$?`
EXPECT: rc=0, «ИТОГ: ВСЁ СОВПАЛО»; М17 гибрида 0.29184 / 0.56321 / 0.73666, т2019 0.22534 / 0.34099 / 0.39538, период по 03.02.2026 0.29154 / 0.55944 / 0.73315 не изменились.
EVIDENCE: пересборка 285 с, rc=0; `--check` 293 с, rc=0: 20 строк «совпал» (в том числе новый `M17_PO_RYADAM.csv`), «сверок: 231, расхождений: 0; макс. отклонение 4.89e-10», «проверка сдвига: G7p_h1, h5, h22 — True», «ИТОГ: ВСЁ СОВПАЛО». `PO_GODAM`, `VKLAD_KOMPONENT`, `VESA_VO_VREMENI`, `TABL_3_5`, `TABL_3_6`, `TABL_3_8` после пересборки совпали с прежними файлами побайтно (`cmp`); SHA256 рядов σ и UREZ не изменились, изменился только `SDVIG_G7p.csv` (столбец `reshenie`). М17 гибрида в `PO_BUMAGAM`: 0.291844 / 0.563214 / 0.736664; т2019 0.225344 / 0.340986 / 0.395381; по 03.02.2026 0.291535 / 0.559445 / 0.733145.

## G3 — шесть замечаний закрыты, по каждому «Было / Стало» в `OTCHET_PAKET.md`
CHECK: `grep -c "Было:" docs/plany/gibrid/paket/G7p/OTCHET_PAKET.md`
EXPECT: ≥ 6 строк «Было / Стало» (п. 1–6) в разделе 11; числа из таблиц пересчитаны после пересборки.
EVIDENCE: `6` (раздел 11, п. 1–6); числа перечитаны из `PO_BUMAGAM.csv`, `M17_PO_RYADAM.csv`, `POPARNO.csv`, `PERIOD_2026.csv`, `SDVIG_G7p.csv` после пересборки; причина расхождения h5 — пересчёт сдвига по общему календарю и по календарю бумаги (0,0084 и 0,0093).

## G4 — границы
CHECK: `git status --short | grep -E "paket|GATES_Z17|test_paket"`; `git status --short docs/plany/gibrid/paket/G6p | wc -l`
EXPECT: изменены `paket*.py`, `test_paket*.py`, `paket/G7p/`, этот файл; `paket/G6p` не менялся; данных позже 27.02.2026 нет.
EVIDENCE: изменены `paket{,_dannye,_prilozhenie,_sigma,_tabl}.py`, `paket/G7p/{OTCHET_PAKET.md,PERIOD_2026,POPARNO,PO_BUMAGAM,TABL_3_7}.csv,PRILOZHENIE.md`; новые — `test_paket_z17.py`, `M17_PO_RYADAM.csv`, этот файл; `data/regen/gl3v_gibrid/paket/G7p/SDVIG_G7p.csv`, `SHA256SUMS.txt` (вне git). `paket/G6p`: 0 строк. Читатель панелей отказывает при дате или цели позже 27.02.2026 (не менялся); отложенная выборка, `test_locked/`, `.env`, `ch4_dev/` не открывались. Общий код не менялся; `svod_reestrov.py` и файлы круга 11 и разбора потерь в `git status` — не мои.

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0
