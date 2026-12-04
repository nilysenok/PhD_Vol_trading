# Круг 2 — код и тесты подхода A (L6, L7, L9), свежий взгляд

Копия `PhD_Vol_trading_gl3v_diap`, ветка `gl3-v-diap`, коммит `8682e3770`, 04.12.2026. Проект не правился. Все пробы шли в чистом клоне ветки вне репозитория: `scratchpad/k2_klon`. Это `git clone --shared` с разреженной выборкой каталогов `scripts`, `tests`, `docs/plany/diap`, `docs/issledovaniya`, `moex_volatility/results/final/strategies`, `moex_volatility/scripts`. Скрипты проб лежат в `scratchpad/k2_kod/`:
- `mut.py` — мутации кода;
- `mut_t.py` — правки таблиц;
- `mut_poz.py` — подмена позиции;
- `ostatki.py` — разбор остатков по AST.

После каждой пробы клон возвращался через `git checkout`, `git status` чистый. Полный прогон l7 не запускался.

## Оценка: 7 из 10

Цепочка в основном замкнута:
- любая правка таблицы видна хотя бы одной командой `--check`;
- подмена позиций видна и в L6, и в L7 (отказ по хэшу);
- на чистом клоне все проверки зелёные;
- тесты не зависят от порядка запуска.

Минусы:
1. Ключ с названием «сверка» (`--sverka`) перезаписывает таблицы и манифест. Поэтому ошибка в коде оценки проходит `l7 --check` с `OK`.
2. Нет одной команды на всю цепочку.
3. У таблиц 4, 5, 6, 7 отчёта нет тестов по значениям.
4. Параметры 2026 года в отчёте искажены (п. 4 ниже). Тест это не ловит: тест на «nan» прячет ошибку подменой строки.
5. Порядок пересборки в разделе «Где лежит» неверный.

## Проверки (замерено)

- `pytest tests/diap -q -k "l6 or l7 or l9 or obshchee"`: 121 passed, 21,6 с. На чистом клоне то же: 121 passed, 21,3 с.
- `l6_a_tablicy.py --check`: OK, код 0, 2 с. `l7 ... --bez-rascheta --sverka`: OK, 3 с. `l7 ... --check`: OK, 4 с. `l9_otchet.py --check`: OK, меньше 1 с. На клоне все тоже OK.
- Полный `pytest tests/diap -q`: 179 passed, 201,5 с. Из них 182,2 с занимает один тест: `test_l3_bezzagljad.py::test_l3_bezzagljad_integr_sber_podmena_prognozov_posle_cut`. Он дважды гоняет полный движок L3 по SBER (`dv.pozicii_tikera`, подходы A–D, все годы). Следующий по времени — `test_l7_manifest` (5,1 с). Остальные тесты быстрее 1,2 с.
- Порядок запуска: файлы в обратном порядке — 121 passed; каждый файл по отдельности — тоже passed. Тесты пишут только в `tmp_path`, глобальное состояние меняют только через `monkeypatch`.
- `git ls-files docs/plany/diap/vyhod docs/plany/diap/tables`: в git лежат `vyhod/l4/*`, `vyhod/l7/{manifest.json, parametry_A_varianty.csv, pozicii_A_varianty.parquet, progon.log}`, все `l6_*.csv` и `l7_*.csv`. Входы из `moex_volatility/results/final/strategies/...`, csv ставки и `fig_4_1_4_2.py` тоже в git. Не в git: `vyhod/ishodnye/`, `vyhod/povtor/` (остатки L3/L4, не в `.gitignore`).

## Подложенные ошибки (клон, `mut.py`, `mut_t.py`, `mut_poz.py`)

| мутация | pytest | l6 `--check` | l7 `--check` | l9 `--check` |
|---|---|---|---|---|
| M1 `a_obshchee.py:68` делитель `n+1` в 2022 | поймал (7 тестов, в т.ч. `test_obshchee_portfel_pervyj_god_*`) | поймал | поймал | OK (таблицы не переписаны) |
| M2 `l9_razdely_b.py:56` периоды переставлены в строках таблицы 6 | **прошёл (121 passed)** | OK | OK | поймал (только сравнением с готовым файлом) |
| M3 `l9_format.py:30` ROUND_DOWN | поймал (7 тестов l9) | OK | OK | поймал |
| M4 `l6_vhod.py:19` период 2 до 02.02.2026 | поймал (`test_l6_period_p1_obrezaet_hvost`) | поймал | OK | OK |
| M5 `l7_ocenka.py:74` граница года сдвинута на 3 дня | поймал (`test_l7_tablicy_stolbcy_sdelok_i_hvost_2026`) | OK | поймал | OK |
| M6 `l6_param.py:76` в периоде 1 показаны параметры 2026 | поймал (`test_l6_po_tikeram_stolbcy_i_pometki`) | поймал | OK | OK |
| M7 `l7_ocenka.py:53` просадка — медиана | поймал (тест известного ответа l7) | OK | поймал | OK |
| M8 `l9_otchet.py:35` в таблицу 2 подставлен период 1 | поймал (`test_tablica1_i_2_raven_l6_svod`) | OK | OK | поймал |
| M7 и M5, затем `l7 --sverka`, затем `l7 --check` | — | — | **OK** (таблицы и `manifest.ocenka` переписаны ключом `--sverka`) | поймал |
| правка `l6_parametry.csv` | прошёл | поймал | — | OK (файла нет во входах l9) |
| правка `l6_po_godam.csv` | прошёл | поймал | — | поймал (SHA в разделе 8) |
| правка `l7_po_tikeram.csv` | поймал (`test_l7_manifest`) | — | поймал | OK (не вход l9) |
| позиция в `vyhod/l4/pozicii_S5S6_daily.parquet` | поймал (5 тестов) | поймал | отказ, код 2 | OK |

## Недостатки

1. **`l7_otbory.py:164-177`: `--sverka` и `--proverka-svoda` пишут.** Без `--check` таблицы перезаписываются, а `manifest.json["ocenka"]` получает хэши текущего кода.
   - Воспроизвести: мутация M7 → `l7 --bez-rascheta --sverka` (OK, код 0, изменены `l7_svod.csv` и `manifest.json`) → `l7 --check` (OK).
   - Чем плохо: команда из списка проверок «лечит» ошибку кода оценки. Ловит только `l9 --check`, и то пока отчёт не пересобран.
   - Сделать: писать только по явному `--zapisat` (или без проверочных ключей вообще); `--sverka` и `--proverka-svoda` не пишут.
2. **Одной команды на цепочку нет.** Нужно пять команд, а `pytest` нигде в «Где лежит» не указан.
   - Сделать: `scripts/diap/a_proverka.sh` (или `l9_otchet.py --vse`), который по очереди запускает l7 `--check --sverka`, затем l6 `--check`, затем l9 `--check` и pytest, и падает на первом ненулевом коде.
3. **У таблиц 4, 5, 7, 7б, 7в отчёта нет тестов по значениям; у таблицы 6 тест проверяет только базовую строку** (`test_l9_otchet.py:172`). Мутация M2 прошла pytest. Тест `test_sha256_vhodov_v_otchete` (`:214`) тавтологичен: SHA считается той же функцией по тем же файлам.
   - Сделать: тесты соответствия этих таблиц строкам `l6_spravochnye`, `l7_svod`, `l7_po_godam`, `l7_parametry_sravnenie` с проверкой подписи периода, как `nesovpadeniya_tablicy1`.
4. **Параметры 2026 года: «поля сигнала и выхода не заданы» (таблица 3б, 34 строки).**
   - Причина. Хвост 2026 выбирает движок V4 (`l7_varianty.py:78-95`, `v4.approach_a_v4`), а не V41. У V4 другая сетка:
     - сигнал S5 без параметров: `SIGNAL_GRIDS["S5"] = {}` (`legacy_c22a4b3/strategies_walkforward.py:83`); опорные уровни дневные классические — `calc_pivot_daily(..., "classic")` и `gen_s5_signals` берёт `pivot_data["classic"]`;
     - у S6 нет `dir_bias` и `filter_set`;
     - выход — сетка Range в форме ATR (`sl_mult`, `tp_mult`, `max_hold`), без ключа `_rm_type`.
   - В `l6_parametry.csv` у 2026 пусты `rm_rm_type`, `sig_pivot_*`, `sig_filter_set`, но `rm_tp_mult` и `rm_sl_mult` заполнены. Например, S5 AFLT: tp 1,0, sl 1,5, hold 8; S6 AFLT: окно 20, dev 2,0, tp 2,0, sl 1,5.
   - `l6_param.py:65-70`: `kratko` ветвится по `rm_rm_type == "atr"` и уходит в ветку pivot/vwap с `nan`.
   - `l9_razdely_a.py:83-89`: заглушки `_NET_S5`/`_NET_S6` заменяют эту строку текстом «не заданы». Заполненные значения выхода ATR в отчёт не попадают.
   - Тест `test_l9_otchet.py:120` («nan» в тексте нет) проходит именно из-за заглушки. Фикстура `test_l6_godam.py:136,147` строит 2026 в формате L4 и потому разницы не видит.
   - Сделать:
     - в `l6_param.parametry` добавить столбец движка (V41 для 2022–2025, V4 для 2026);
     - в `kratko` для V4: S5 — «pivot daily classic», выход «atr tp/sl», у S6 без bias и фильтров;
     - в `_PER` добавить «daily → дневные»;
     - удалить `_NET_S5`/`_NET_S6`;
     - тест известного ответа на настоящей строке V0 2026 из `parametry_A_varianty.csv`;
     - пересобрать l6 и l9.
5. **Порядок пересборки неверен.** `l9_razdely_b.py:99-101` («Где лежит») ставит l6 раньше l7, хотя l6 читает `vyhod/l7/parametry_A_varianty.csv` (`l6_param.py:18`), а также `tables/l2_ustojch_bumagi.csv` и `vyhod/l4`.
   - Без `vyhod/l7` команда l6 `--check` падает с трассой `FileNotFoundError`, код 1. По соглашению 1 означает «расхождение», а это отказ, код 2. Так же ведёт себя l7 `--bez-rascheta` без `manifest.json`.
   - Тесты `test_l7_manifest` (8 штук) при этом молча пропускаются (`skipif`, `:20`), и pytest остаётся зелёным.
   - Нигде не сказано, что полный l7 идёт около 20 минут (`manifest.json`: `vremya_vsego_s` 1171,2) и что есть `--bez-rascheta`.
   - `L6_OTCHET.md:4` и `L7_OTCHET.md:8` дают команды своего листа, но без порядка L2 → L4 → L7 → L6 → L9.
   - `L7_OTCHET.md:14`: в перечне раздела `ocenka` нет `a_obshchee.py`, хотя в коде он есть (`l7_otbory.py:35`).
6. **Два определения одного и того же.**
   - `proverit_daty`: `a_obshchee.py:35` и `l7_raschet.py:18`.
   - `sha256`: `l3_proverka.py:26` и `l9_format.py:88`.
   - Конец периода 1: `l6_vhod.py:18` (30.12.2025), `l7_ocenka.py:23` (31.12.2025), а также строка `"2022-01-03..2025-12-30"` в `l7_ocenka.py:24` — из неё l9 берёт подписи периодов.
   - Год хвоста 2026 записан трижды: `l6_param.py:19`, `l7_ocenka.py:29,44`, `l6_a_tablicy.py:59`.
7. **Переадресации и остатки** (`ostatki.py`):
   - `l7_stavka.py` целиком состоит из реэкспорта, а `Y` в нём — только для теста (`:12`);
   - `l7_ocenka.py:19`: `l2_vesa` импортирован только ради `monkeypatch` в тестах;
   - реэкспорт в `l6_vhod.py:14`, `l6_raschet.py:27`, `a_obshchee.py:19`;
   - `l6_tabl.py:32`: параметр `pr` у `_prichina` не используется;
   - `progon.log` открывается на дозапись (`l7_raschet.py:46`): в файле 51 строка, то есть три прогона по 17 бумаг;
   - функций длиннее 60 строк и файлов длиннее 500 строк нет; `try/except` оправданы; `errstate` в `a_obshchee.py:67` адресный, с проверкой конечности.

Не проверено: полный прогон l7 и пересборка с нуля без `vyhod/l4` (L4 не входил в предмет).
