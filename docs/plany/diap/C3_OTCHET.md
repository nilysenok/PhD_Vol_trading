# Ц3 — прогон, реестр, ворота, отчёт: отчёт листа (kodir, 06.12.2026)

Статус: **готово** (гейты G1–G9 закрыты, `GATES_C3.md`). Настоящие данные и настоящий `docs/plany/diap/cel/` не затронуты: реестр, замок, ворота и отчёт проверены только во временных каталогах тестов; период проверки в настоящих файлах не читался.

## Что сделано (файлы)
- `scripts/diap/c_reestr.py` — реестр `cel/reestr.csv` только на дополнение и печать `reestr_pechat.csv` (цепочка sha256; печать сверяется перед каждой записью; правка, удаление, перестановка, строка мимо печати — расхождение). `klyuch_vhodov()` — формула раздела 6 контракта.
- `scripts/diap/c_progon.py` — карточка (`chitat_kartochku`, `proverit_kartochku`), `dopushchen`, `luchshij`, `progon` (стык 21; до трёх процессов, строки пишет только родитель), `sverit_reestr` (пересчёт без записи).
- `scripts/diap/c_vorota.py` — `otkryt` (стык 23, порядок шагов 1–8 раздела 2.5), `sverit_vorota`, `OtkazOtkrytiya` (`SystemExit` с кодом 2 и текстом «отказ: …»).
- `scripts/diap/c_otchet.py` — `tablica` (стык 24); `scripts/diap/c.py` — `--run/--tolko/--processov`, `--vorota`, `--otchet`, `--check`.
- Тесты: `tests/diap/test_c_progon.py` (Т3.6, Т3.9, общие подмены), `test_c_reestr.py` (Т3.1, Т3.7), `test_c_vorota.py` (Т3.2–Т3.5), `test_c_otchet.py` (Т3.8), `test_c_integr.py` (Т3.10, настоящие Ц1 и Ц2 на синтетическом рынке через `puti`).

## Проверено (команды — в GATES_C3.md)
`pytest` своих четырёх файлов: 76 passed; `test_c_integr.py`: 3 passed (8 с: `--run` с `--processov 10` → пул из 3 процессов → пропуск → `--vorota` ×2 с `sverka_R = 1` → `--otchet` → `--check` = 0; порча баров с T не меняет позиции до T; сделки открыты по `open` бара входа); все `test_c_` в `tests/diap`: 379 passed (с тестами соседей). `py_compile` — ок. `--help`, код 2 без режима — ок.

## Таблица «тест — мутация — упал» (мутация — копия файла во временном каталоге; база без мутаций: 76 passed)
| Т | Мутация | Файл | Упал | Первый упавший тест |
|---|---|---|---|---|
| 3.1 | запись без печати | c_reestr | да | test_dopisat_nomera_i_formaty |
| 3.1 | sha строки без части столбцов | c_reestr | да | test_pechat_cepochka_po_formule |
| 3.1 | повтор хэша не помечен | c_reestr | да | test_povtor_haha_popytka_odna |
| 3.1 | попытки по строкам, не по хэшам | c_reestr | да | test_povtor_haha_popytka_odna |
| 3.1 | цепочка без предыдущего звена | c_reestr | да | test_pechat_cepochka_po_formule |
| 3.1 | проверка цепочки убрана | c_reestr | да | test_pravka_s_peresborkoj_sha_bez_cepochki_lovitsya |
| 3.1 | дописывание при испорченной печати | c_reestr | да | test_pravka_staroj_stroki_lovitsya |
| 3.1 | число строк реестра и печати не сверяется | c_reestr | да | test_stroka_bez_pechati_lovitsya |
| 3.2 | проверка пропуска убрана | c_vorota | да | test_bez_propuska_otkaz_zamka_net_dannye_ne_chitany |
| 3.2 | хэш пропуска не сверяется | c_vorota | да | test_propusk_nepolnyj_ili_chuzhoj_otkaz[izm5] |
| 3.3 | замок пишется после чтения данных | c_vorota | да | test_otkrytie_uspeh_zamok_do_chteniya_i_povtor_otkaz |
| 3.3 | замок не мешает повторному открытию | c_vorota | да | test_otkrytie_uspeh_… (повтор) |
| 3.4 | сравнение sha_koda убрано | c_vorota | да | test_sha_koda_ne_shoditsya_otkaz[sha-0-sha-1] |
| 3.4 | хэш описания не пересчитывается | c_vorota | да | test_hash_opisaniya_ne_ravnen_zapisannomu |
| 3.5 | сверка R всегда 1 | c_vorota | да | test_sverka_R_nol_esli_schyot_inoj |
| 3.5 | в dni.parquet дни до 2022 | c_vorota | да | test_papka_otkrytiya_chetyre_fajla_dni_ot_2022 |
| 3.5 | ряд диссертации заменён основным | c_vorota | да | test_stroka_vorota_csv_okna_sverka_ryad_dissertacii |
| 3.5 | `--check` не смотрит sverka_R | c_vorota | да | test_sverka_R_nol_esli_schyot_inoj |
| 3.6 | режим счёта — проверка | c_progon | да | test_progon_pishet_stroki_po_oknam |
| 3.6 | потолок процессов 5 | c_progon | да | test_chislo_processov_ne_bolshe_trekh |
| 3.6 | R1 и R2 считаются по окну R | c_progon | да | test_progon_pishet_stroki_po_oknam |
| 3.6 | пара с тем же sha_koda не пропускается | c_progon | да | test_progon_propuskaet_paru_s_tekushchim_sha |
| 3.7 | пересчёт реестра не сравнивает числа | c_progon | да | test_sverit_reestr_lovit_podmenennoe_chislo |
| 3.7 | `--check` всегда зелёный | c | да | test_check_krasnyj_ot_pravki_staroj_stroki |
| 3.8 | строка 61 знак (столбец 12) | c_otchet | да | test_tablica_izvestnyj_otvet (ValueError) |
| 3.8 | проверка ширины пропускает 61 | c_otchet | да | test_shirina_61_znak_otkaz |
| 3.8 | попытки по строкам, не по хэшам | c_otchet | да | test_tablica_izvestnyj_otvet |
| 3.8 | прежние 62/74 не прибавлены | c_otchet | да | test_tablica_izvestnyj_otvet |
| 3.8 | точка вместо запятой | c_otchet | да | test_tablica_izvestnyj_otvet |
| 3.8 | DSR без прежних попыток в N | c_otchet | да | test_dsr_po_kontraktu |
| 3.8 | DSR по годовому Шарпу | c_otchet | да | test_dsr_po_kontraktu |
| 3.8 | открытые варианты игнорируются | c_otchet | да | test_tablica_izvestnyj_otvet |
| 3.8 | отставания в долях, не в процентах | c_otchet | да | test_tablica_izvestnyj_otvet |
| 3.9 | допуск `>` как `>=` | c_progon | да | test_dopushchen_vse_usloviya_i_granicy |
| 3.9 | допуск карточки не применяется | c_progon | да | test_dopushchen_v_stroke_reestra |
| 3.9 | luchshij: при равенстве меньший Шарп | c_progon | да | test_luchshij_po_umolchaniyu_i_pravilu |

Итого 36 мутаций, упали 36. Скрипт — вне репозитория (каталог сессии, `mutacii_c3.py`), повторяется командой из G3.
Мутация Т3.10 «исполнение на баре сигнала» в Ц2 не подкладывалась (чужой файл): сквозной тест проверяет следствие — цена входа каждой сделки равна `open` бара входа, не `close` этого бара, перед баром входа есть бар сигнала; сама мутация — в `test_c_ispolnenie.py` Ц2а (Т2.2).

## Отступления от контракта (до выводов)
1. **Два столбца реестра и два столбца ворот сверх контракта**: `R_skos`, `R_kurtosis` (после `klyuch_vhodov`) и `V_skos`, `V_kurtosis` (в конце `vorota.csv`). Без них DSR (стык 14: нужны `skos`, `kurtosis`) не посчитать из файлов; `sharpe_den` выводится из `sharpe_ew/√(n/L)` по контракту. Откат — убрать четыре столбца (DSR станет «—»).
2. Сигнатуры шире стыков 21–24: `progon(..., variant=None, puti=None, papka_kart=KARTOCHKI)`, `otkryt(..., variant=None, puti=None, now=None)`, `tablica(reestr, vorota, pravilo=None, dannye=None, pokaz=None)`; `--processov` в командной строке. `variant` — подмена `c_variant` (в списке подмен задания её не было; нужна для канона и хэша).
3. Печать: цепочка = sha256(`прежняя|sha_строки|номер`) с разделителем «|»; sha — по всем 44 столбцам, **включая** `klyuch_vhodov` (в `m_pechat.py` ключ в печать не входил: там его пересчитывали позже; у строк Ц он пишется вместе со строкой и не меняется).
4. Таблица владельца: «разр.» показывает окно R **того же** варианта, что открыт («пров.»); нет открытых — лучший по `luchshij` из **всех** попыток стратегии (не только допущенных), «пров.» — «—». Добавлена строка «№ варианта». DSR на разработке — «—» при менее двух строках Ц у стратегии. Строка V26 — только Шарп и доходность (шесть показателей и отставания для 24 дней не печатаются).
5. `sdelki.csv`, `dni.parquet`, `pozicii.parquet` открытия — с 01.01.2022: сделка относится к открытию по дате входа (`vhod`).
6. Пул процессов — только при настоящих модулях; при любой подмене (`dannye`, `dvizhok`, `pokaz`) счёт идёт в одном процессе. Строки реестра пишет только родительский процесс, в порядке карточки.
7. `--check`: замок без результата (падение после шага 5) — красный; вариант с прежним `sha_koda` только печатью (по контракту), число таких строк называется в выводе.
8. Режим `proverka` вызывается тремя строками `c_vorota.py` (загрузка, ряд диссертации внутри `with dannye.vorota`); `--run`, `--otchet`, `--check` его не касаются (grep в G5).
9. Не сделано: сверка печати с `git show HEAD` (как `m_pechat.sverit_s_head`) — каталога `cel/` в git ещё нет; после первого коммита реестра её стоит добавить отдельным листом. Печать защищает от правки реестра, но не от одновременной перестройки реестра и печати вместе.

## Ошибки соседей (не правил)
- `tests/diap/test_c_dvizhok.py` (Ц2б), `test_poryadok_vybor_dopusk_top_n`: после `monkeypatch.undo()` тест вручную пишет `sys.modules[imya] = m` для подмен `c_signaly`/`c_ispolnenie`, и они остаются до конца сессии pytest. Следующий тест с настоящими модулями получает подмену (`KeyError: 'otkl_atr'`; у меня — при общем прогоне `-k test_c_` до обхода). Исправить — убрать ручную запись или восстановить прежние значения. Мой `test_c_integr.py` берёт настоящие модули сам и состояние `sys.modules` восстанавливает.
- `C_KONTRAKT.md`, 2.5: в столбцах `reestr.csv` и `vorota.csv` нет `skos`, `kurtosis` (нужны стыку 14) — см. отступление 1; контракту нужна запись.

## Как запускать дирижёру
`python3 scripts/diap/c.py --run C7 [--tolko 1,2] [--processov 3]` — карточка `kartochki/C7_varianty.json`; `--vorota <номер строки реестра>` — после записи строки в `cel/propuska.csv` (`v,data,nomer,strategiya,hash,sha_koda,proveril`); `--otchet` → `cel/otchet.md`; `--check` → код 0/1. Падение `--vorota` после записи замка — повторный запуск отказан («замок есть»), решает дирижёр. Первый запуск на настоящих данных не делался.
