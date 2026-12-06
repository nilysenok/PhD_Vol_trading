# Ц4 — три новых поля варианта `derzhat_dnej`, `filtr_shirina`, `razmer` — отчёт kodir, 06.12.2026

Статус: **готово** (гейты 9 из 9, `GATES_C4.md`). Данные: тесты — синтетика; п. 6 — настоящий рынок разработки (бары ≤ 30.12.2021, только `zagruzit("razrabotka", …)`). Период проверки не читался. Не коммичено.

## Сделано (файлы)
- `scripts/diap/c_variant.py` (203 строки): поля `derzhat_dnej` (null | 1…20), `filtr_shirina` (null | 2…17), `razmer` ((0, 1], float, умолчание 1.0); `derzhat_dnej` при `perenos=false` — `OtkazVarianta`; в `kandidaty`: `razmer` запрещён (`NELZYA_V_ZAMENE`), `filtr_shirina` и `derzhat_dnej` разрешены (замена нормализуется вместе с базой: замена `perenos=false` при заданном `derzhat_dnej` — отказ).
- `scripts/diap/c_ispolnenie.py` (358): выход `derzhat_dnej` в ядре (`_dni_bumagi` — номер дня бумаги и два массива решения; `_prichina` — причина `vremya`); `razmer` — множитель после `ves` в `_parametry`; `chislo_vynuzhdennyh(sdelki, vremya_vyhoda=None)`.
- `scripts/diap/c_signaly.py` (163): `primenit_shirinu(rynok, sob, porog)` — счёт по сетке времени (`i_setki`) между бумагами; `sobytiya` не менялась.
- `scripts/diap/c_dvizhok.py` (231): вызов `primenit_shirinu` в `_Raschet._sobytiya` (после событий каждой бумаги, до ядра); `filtr_shirina` добавлен в `TOLKO_VHOD`; счётчик вынужденных переносов при `derzhat_dnej`.
- `tests/diap/test_c_c4.py` (363, 43 теста): Т4.1–Т4.5 и проверки полей; `tests/diap/test_c_dvizhok.py` — п. 5 (одна строка); `tests/diap/test_c_variant.py` — перечень полей.
- `c_otbor.py` не менялся; файлы Ц1 и Ц3 не менялись.

## Правки прежних тестов (каждая — строкой)
1. `test_c_variant.py`: в `S5_POLNOE` добавлена строка `"derzhat_dnej": None, "filtr_shirina": None, "razmer": 1.0` (перечень полей канона дополнен; проверка не ослаблена).
2. `test_c_dvizhok.py::test_poryadok_vybor_dopusk_top_n`: после `monkeypatch.undo()` подмены ставятся через `monkeypatch.setitem(sys.modules, …)` вместо `sys.modules[imya] = m` — после теста `sys.modules` прежний. Смысл проверки и утверждения те же. Страж — `test_c_c4.py::test_dvizhok_ne_ostavlyaet_podmen_v_sys_modules`: на прежнем файле падает (`c_signaly`, `c_ispolnenie` остаются подменой), на исправленном проходит.

## Решения по пробелам раздела 8 (отступления от буквы нет; каждое — строкой)
1. «Позиция, открытая в день D» — день **бара исполнения входа** (по открытию), не бара сигнала: сигнал на последнем баре дня D−1 даёт вход в день D.
2. При совпадении на одном баре решения `derzhat_dnej` и стопа/цели/уровня/`maks_barov`/`protiv` порядок п. 6 контракта: `vremya` первой (как у выхода без переноса); «остальные выходы действуют раньше» понято как раньше по времени (проверено `test_t41_ostalnye_vyhody_ranshe_derzhat`: `maks_barov=3` выходит раньше).
3. `vynuzhdennyh_perenosov` при `derzhat_dnej`: сделка с причиной `vremya`, исполненная на баре с началом раньше `vremya_vyhoda` в другой день (первый бар после дня без бара ≥ `vremya_vyhoda`). Прежнее правило («`vremya` и другой день») считало бы все выходы `derzhat_dnej`. Без `derzhat_dnej` правило прежнее.
4. `razmer` применяется во всех прогонах (кандидаты `vybor`, «бумажный» ряд `dopusk_bumagi`): `porog` допуска сравнивается с суммой «бумажного» `net`, уже умноженного на `razmer`. Требует решения, если порог задан в долях при `razmer = 1` (класс B, умолчание — так).
5. `filtr_shirina`: «число бумаг» — различные бумаги с хотя бы одним сырым событием стороны в этот день на барах с `i_setki` ≤ бара t; события самого бара t входят (оба события на одном баре пропускаются при пороге 2); стороны считаются раздельно.
6. Вне `poschitat` (прямой вызов `pozicii` и `sobytiya`) `filtr_shirina` не действует: счёт по бумагам — только в `c_dvizhok`.

## Проверено командами (вывод)
- `python3 -m pytest tests/diap -q -k test_c_ -p no:cacheprovider` → `422 passed, 1088 deselected in 42.63s` (379 прежних + 43).
- G5: `pytest test_c_dvizhok.py test_c_integr.py test_c_ispolnenie.py` в порядках прямом, обратном, третьем → `80 passed` ×3; с `-p no:randomly` → `80 passed`; шесть файлов Ц вперемешку → `195 passed`.
- `python3 -m py_compile scripts/diap/c_*.py tests/diap/test_c_*.py` — чисто; самопроверки `c_variant.py`, `c_signaly.py`, `c_ispolnenie.py` — пройдены.
- Файл ≤ 500: макс. 358 (скрипты), 363 (тест); функция ≤ 60: макс. 30 (скрипты).

## Таблица мутаций (копия `scripts/diap` в каталоге сессии, одна замена текста, `C_DIAP_SKRIPTY`; 17 из 17 «упал: да», контроль без мутации — `43 passed`)
| Тест | Мутация | Упал | Первый упавший тест |
|---|---|---|---|
| Т4.1 | выход в день D+k−1 | да | `test_t41_vyhod_v_18_00_dnya_D_plyus_1…` |
| Т4.1 | выход по закрытию вместо открытия (решение на самом баре ≥ `vremya_vyhoda`) | да | `test_t41_vyhod_v_18_00…` |
| Т4.1 | счёт по календарным дням, не по дням бумаги | да | `test_t41_propusk_dnya_u_bumagi…` |
| Т4.1 | k игнорируется (всегда 1) | да | `test_t41_propusk_dnya_u_bumagi…` |
| Т4.1 | нет выхода в дне без бара ≥ `vremya_vyhoda` | да | `test_t41_net_bara_posle_vremeni_vyhoda…` |
| Т4.1 | счётчик вынужденных без `vremya_vyhoda` | да | `test_t41_schetchik_vynuzhdennyh_v_poschitat` |
| Т4.2 | проверка `perenos` убрана | да | `test_t42_derzhat_bez_perenosa_otkaz[pole0]` |
| Т4.3 | счёт по всему дню (включая будущие бары) | да | `test_t43_tri_bumagi_sobytiya_11_12_14_porog_2` |
| Т4.3 | `side="left"`: события того же бара не считаются | да | `test_t43_tri_bumagi…` |
| Т4.3 | дни суммируются | да | `test_t43_dni_ne_summiruyutsya` |
| Т4.3 | стороны смешиваются | да | `test_t43_odin_bar_porog…storony_ne_smeshivayutsya` |
| Т4.3 | фильтр не подключён в `poschitat` | да | `test_t43_tri_bumagi…` |
| Т4.3 | `filtr_shirina` не поле входа (`vybor po=bumaga` + `top_n`) | да | `test_vybor_bumaga_s_top_n_filtr_shirina…` |
| Т4.4 | комиссия без множителя размера (`sign` вместо `abs(Δpoz)`) | да | `test_t44_razmer_masshtabiruet…[dop0]` |
| Т4.4 | `razmer` не применяется | да | `test_t44_razmer_masshtabiruet…[dop0]` |
| Т4.5 | `filtr_shirina` заглядывает на 3 шага сетки вперёд (прогон только `-k t45`) | да | `test_t45_porcha_budushchego…[0]` |
| Т4.5 | `filtr_shirina` считает события всего дня (только `-k t45`) | да | `test_t45_porcha_budushchego…[4]` |

Т4.5: 10 случайных вариантов (S6, перенос, `derzhat_dnej` ∈ {—,1,2,3}, `filtr_shirina` ∈ {—,2,3,4}, `razmer` ∈ {0,25; 0,5; 1}, `top_n`, `vybor` с кандидатами из новых полей); порча цен и объёмов всех баров с T — позиции до T, дни до T и сделки с входом до T прежние.

## Прогон п. 6 — настоящий рынок разработки (скрипты сессии `prog_p6.py` и `mut_c4.py` — в `/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/`, в репозиторий не кладутся; показатели качества не выводились)
Бары: H1 291 751 строка, 09.06.2014 10:00 … 30.12.2021 18:00; M10 (часы 10…18) 1 681 743 строки, … 30.12.2021 18:40. Время `poschitat` — три вызова подряд (второй и третий — после прогрева); загрузка H1 0,1 с (кэш), M10 2,4 с.

| Рынок | Описание | Время, с | Сделок | Причины выхода | Вынужд. переносов | Длина «день входа + 1 день» |
|---|---|---|---|---|---|---|
| H1 | S5 пробой R2, long | 0,35 / 0,08 / 0,06 | 3 153 | `vremya` 3 151; `otkryta` 2 | 0 | 3 151 из 3 153 (99,9 %); из закрытых — 100 % |
| H1 | S6 пробой VWAP, long, 0,5 ATR | 0,05 / 0,05 / 0,05 | 1 510 | `vremya` 1 510 | 0 | 1 510 из 1 510 (100 %) |
| M10 | S5 | 0,20 / 0,19 / 0,19 | 3 660 | `vremya` 3 657; `otkryta` 3 | 3 | 3 654 из 3 660 (99,8 %); 3 сделки длиной 2 дня — вынужденные |
| M10 | S6 | 0,18 / 0,18 / 0,18 | 2 648 | `vremya` 2 648 | 1 | 2 647 из 2 648 (100 %); 1 сделка длиной 2 дня — вынужденная |

`otkryta` — вход 30.12.2021, выход пришёлся бы на 31.12 (баров после 30.12 в разработке нет). Совпадение «сделок длиной 2 дня» с числом вынужденных переносов — независимая проверка счётчика. S6 H1: в декабре 2021 всего 8 входов (тихий месяц; события на ряде бумаг проверены отдельно — NaN нет, событий действительно нет). Цели скорости (H1 ≤ 1 с, M10 ≤ 5 с) выполнены с запасом; `vybor`/`dopusk_bumagi` в п. 6 не использовались.

## Не сделано / требует решения
- Ничего из листа. Решение класса B — п. 4 раздела «Решения»: порог `dopusk_bumagi` при `razmer < 1`.
- Замечание для Ц3: `sha_koda()` (хэш файлов `c_*.py`) изменился — записей реестра с прежним хэшем кода не должно быть (по разделу 8 реестр пуст).
