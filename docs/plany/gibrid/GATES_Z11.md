# Гейты Z11 — пакет для принятой цепочки гибрида (планка 0 взята) — kodir
Ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z11_paket.md`. Гейты записаны 08.12.2026 до работы; EVIDENCE — после прогона (08.12.2026). Коммита нет. Блок владельца Г-001 получен через задание дирижёра; напрямую блоков нет.

## G1 — тесты, мутации ловятся
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_paket*.py -q; echo rc=$?`
EXPECT: rc=0. Известные ответы: RMSE и MAE (определение `tab3`: уровни RV, пул строк, ×10⁴), разбиения по годам (сумма долей = 1) и бумагам (среднее по бумагам = М17), эффективные веса (сумма = 1, воспроизводят прогнозы правил), проверка сдвига (утечка ловится). Мутации: RMSE по ln RV / √RV вместо определения `tab3`; год по дате цели вместо даты прогноза; попарный тест со знаком наоборот.
EVIDENCE: `30 passed in 4.50s`, rc=0 (`test_paket.py` 17, `test_paket_vesa.py` 13). Мутации и их тесты: RMSE по ln RV, по √RV, среднее RMSE бумаг вместо пула — `test_mutaciya_rmse_ne_po_opredeleniyu_tab3` (3 варианта; ответ расходится больше 0,1 %); год по `tp` вместо `date` — `test_mutaciya_god_po_date_celi_lovitsya` (подмена `metr._god`, свойство «год по дате прогноза» ложно); знак d_t наоборот — `test_mutaciya_poparno_znak_naoborot_lovitsya` (подмена `PM.d_gibrid`, свойство знака ложно); эластичность в уровнях заменена весами — `test_mutaciya_elastichnost_urovnya_zamenena_vesami_lovitsya` (отказ: сумма ≠ 1); «без ДВ» с включённым ДВ — `test_mutaciya_bez_dv_ostavlyaet_dv_lovitsya`; утечка σ на +1 день — `test_proverka_sdvig_chestnyj_ryad_ok_a_utechka_net`; подмена М17 в таблице на 1e-6 — `test_nezavisimyj_schet_sovpadaet_i_lovit_podmenu`. Тест на дыру в подставном ряде 2026 года поймал настоящий дефект (пометка «ждёт круга 7» не ставилась в `PO_GODAM`/`PO_BUMAGAM`) — исправлено до финального прогона.

## G2 — `--check` на цепочке Г6п
CHECK: `python3 -m models_v2.gl3v.gibrid.paket --ryady data/regen/gl3v_gibrid/krug_6 --imya G6p --check; echo rc=$?`
EXPECT: rc=0; М17 гибрида в `PO_GODAM.csv` и `PO_BUMAGAM.csv` равна `krug_6/REZ.csv` (`G6_DV`) до 1e-9 и совпадает с 0.2927 / 0.5643 / 0.7381 (full) и 0.2256 / 0.3413 / 0.3954 (т2019) до четвёртого знака; М17 компонент — с `sverka/SVERKA_M17_OBSHCHIE.csv` до 5e-7; пересчёт цепочки Г6п из панелей совпал с рядами; все таблицы и ряды совпали с записанными.
EVIDENCE: пятнадцать строк «совпал» (PO_GODAM, PO_BUMAGAM, POPARNO, TABL_3_5…3_8, VKLAD_KOMPONENT, VESA_VO_VREMENI, SIGMA ×3, SDVIG, PRILOZHENIE, SHA256SUMS); «сверок: 105, расхождений: 0; макс. отклонение 4.89e-10» (М17 гибрида против REZ — 6 срезов; четыре знака — 6; М17 компонент против записок — 18; пересчёт цепочки против рядов, отн. |Δf| = 0, — 6; p против `ZNACH.csv` круга 6 — 27; независимый М17 из файлов рядов и по годам — 36; PO_GODAM = PO_BUMAGAM — 6); «проверка сдвига: G6p_h1, h5, h22 — True»; «ИТОГ: ВСЁ СОВПАЛО» (rc 0). Запись и `--check` — по ~7 минут, три процесса.

## G3 — таблицы, ряды для стратегий (проверка сдвига), приложение
CHECK: наличие `PO_GODAM, PO_BUMAGAM, VKLAD_KOMPONENT, VESA_VO_VREMENI, POPARNO, TABL_3_5…TABL_3_8` и `PRILOZHENIE.md` в `docs/plany/gibrid/paket/G6p/`; `SIGMA_G6p_h{1,5,22}.parquet`, `SDVIG_G6p.csv`, `SHA256SUMS.txt` в `data/regen/gl3v_gibrid/paket/G6p/`.
EXPECT: все файлы есть; проверка сдвига `ok` на трёх горизонтах; столбцы второго периода без рядов цепочки пусты с пометкой «ждёт круга 7»; ширина таблиц приложения ≤ 100 знаков.
EVIDENCE: все 10 файлов таблиц и приложения (+ `OTCHET_PAKET.md`) и 5 файлов данных есть (`ls`); `SDVIG_G6p.csv`: максимум на k = 0 по уровню и приращениям, `ok` True на h1, h5, h22; в `PO_GODAM.csv`, `PO_BUMAGAM.csv`, `TABL_3_6.csv`, `TABL_3_8.csv` для периода «2017–03.02.2026» гибрид пуст, пометка «ждёт круга 7»; макс. ширина таблицы `PRILOZHENIE.md` — 100 знаков (проверено скриптом). `--ryady2026` проверен тестом на подставном ряде (`test_ryady2026_zapolnyayut_vtoroj_period`).

## G4 — отчёт пакета
CHECK: `docs/plany/gibrid/paket/G6p/OTCHET_PAKET.md`: числа сверены с таблицами.
EXPECT: что собрано, статус «разработка, после независимой проверки Г5п; ДВ — ждёт проверки», хэши входов, соответствие таблиц 3.5–3.8 образцу `tab3`, определения RMSE и MAE, чего нет.
EVIDENCE: разделы 1–10 заполнены; числа разделов 4–6 взяты из `PO_GODAM`, `PO_BUMAGAM`, `POPARNO`, `TABL_3_8`, `VKLAD_KOMPONENT`, `VESA_VO_VREMENI`, `SDVIG_G6p` после финального прогона (перечитаны из файлов); sha256 шести рядов Г6п — раздел 9 (`shasum -a 256`).

## G5 — границы
CHECK: `git status --short`; максимальные даты в читаемых панелях.
EXPECT: новые файлы только из списка владения; общий код не менялся; коммита нет; данных позже 27.02.2026 нет.
EVIDENCE: `git status --short` — мои новые файлы: `paket{,_dannye,_metr,_tabl,_vesa,_vklad,_sigma,_prilozhenie}.py`, `test_paket{,_vesa}.py`, `docs/plany/gibrid/paket/`, `GATES_Z11.md`; `data/regen/gl3v_gibrid/paket/` вне git (исключение `.git/info/exclude`). Изменённый `svod_reestrov.py` и `krug7_*`, `pravila_dk/v4`, `rasshir7`, `sverka_x032`, `krug_7/` — исполнителя круга 7, не мои. Общий код не менялся (на время расчёта сужаются `smes.KOMP` и `pravila_p.BAZA` в процессе, с возвратом). Читатель панелей (`paket_dannye.zagruzit`) отказывает при дате или цели позже 27.02.2026; максимум в панелях Y2026: дата прогноза 02.02.2026, цель 03.02.2026; отложенная выборка и `test_locked/` не открывались.

## Реестр
закрыто 5 из 5; ABANDON: 0; pending: 0
