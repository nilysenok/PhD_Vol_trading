# GATES — M9a, круг 5 честного отбора и замечания кода круга 4, kodir, 05.12.2026 (13:10 → 16:05 по `date`)

Реестр: **закрыто 7 из 10** (G1–G6, G10). **Не закрыты G7, G8, G9** — одним красным тестом чужого листа (`test_m_otchet_m9b.py::test_p4_real_znak_u_401`, ждёт выбранный № 401; после круга 5 выбран № 501); остальные шаги этих гейтов OK. Подробности — `M9a_OTCHET.md`.

## G1 — прежние строки реестра и сверка E1
CHECK: python3 scripts/diap/m_krug.py --kartochka K1 --krug 1 --sverka-e1; сравнение строк реестра с `git show HEAD:…reestr_popytok.csv`
EXPECT: код 0; прежние 126 строк — побайтно префикс файла
EVIDENCE: «E1: 12 показателей совпали, макс. разность 0.00e+00 ≤ 1e-9», код 0; `prefiks.py`: «реестр: строк в HEAD 127 (с заголовком) сейчас 134, прежние байты — префикс: True»; печать: «строк в HEAD 126 сейчас 133, прежние значения по общим столбцам совпадают: True, новых столбцов: [stolbcy]». ЗАКРЫТ

## G2 — раздел А: 8 замечаний → тесты → мутации ловятся; восстановление части круга 1 побайтно
CHECK: pytest tests/diap/test_m_krug5_*.py; восстановление реальной части круга 1 (копия) — сравнение байтов
EXPECT: passed; 17 из 17 частей круга 1 побайтно равны; мутации ловятся или названы эквивалентными
EVIDENCE: `pytest tests/diap/test_m_krug5_kod.py …vyzhivshie.py …vyzhivshie_otchet.py …stolbcy.py`: 19 + 17 + 8 + 8 = 52 теста passed (вместе с `test_a_proverka.py` — «73 passed in 14.12s»; затем в составе 587 passed); реальные части (копия, `vosst_krug1.py`): «вариант 01 S5 (a2dd7301…): поле klyuch у исходных частей [False]; восстановлено 17, побайтно равны 17 из 17; 24 с» и «вариант 05 S6 (11226670…): 17 из 17; 52 с» (до правки: 0 из 17); мутации: `test_m_mutacii_krug5_integr.py` — 49 ловятся + 1 эквивалентная (`-m integr`: 111 passed, 1047 с). ЗАКРЫТ

## G3 — раздел Б: три контроля
CHECK: «честный сейчас» ≈ 100 % в 2023–2025, № 21 круга 1 в 2023 — 50/50 HYDR и VTBR; строки выбранных в m_luchshij_*; повторы № 402→202, 405→204, 408→407
EXPECT: контроли сошлись (расхождение — записать)
EVIDENCE: `kontrol_ves.py`: «честный сейчас» 2023 / 2024 / 2025 — 100,0000 % (max 99,999998); «№ 21 круга 1 2023 100,0000 % {HYDR: 0,5, VTBR: 0,5}»; `tablicy_kontrol.py`: роли `luchshij_po_mere` S5 № 209, S6 № 307 и `vybran_po_2018_2021` S5 № 318, S6 № 501 в обеих таблицах; повторы круга 4: {402: 202, 405: 204, 408: 407}; прежние строки всех таблиц — префикс (m_krug1…4, luchshij_*, m_validaciya: не префикс [] ). ЗАКРЫТ

## G4 — сверка валидации K5 с карточкой
CHECK: python3 scripts/diap/m_krug.py --kartochka K5 --krug 5 --period validaciya
EXPECT: Шарп до 0,005, экспозиция до 0,01 п. п., входы точно — все семь
EVIDENCE: «валидация 2018–2021: вариантов 7, к счёту 7 … готово за 1185 с, строк добавлено 7»; сверка (`tablica_otcheta.py`): Δ Шарпа −0,0003 / −0,0003 / −0,0002 / −0,0004 / +0,0003 / +0,0001 / +0,0002; Δ экспозиции −0,0038 / −0,0031 / −0,0004 / −0,0034 / +0,0009 / +0,0016 / +0,0033 п. п.; входы 46/14/33/42/28/2/3 — равны; `m_validaciya.csv` 128 строк. ЗАКРЫТ (расхождений нет)

## G5 — круг 5
CHECK: python3 scripts/diap/m_krug.py --kartochka K5 --krug 5; повтор
EXPECT: код 0; 7 строк круга 5; повтор «к счёту 0»
EVIDENCE: «вариантов 7, к счёту 7 … готово за 522 с», код 0; реестр 133 строки (круг 5 — 7); повтор: «вариантов 7, к счёту 0 … готово за 5 с», код 0; повтор валидации: «к счёту 0». ЗАКРЫТ

## G6 — разведка соседей
CHECK: python3 scripts/diap/m_razvedka.py; grep реестра и m_validaciya.csv
EXPECT: таблица; № 501 = 0,650 / 0,51 % / 46; строк разведки в реестре и валидации нет
EVIDENCE: «контроль № 501: 0.650 / 0.51 % / 46 против карточки 0.650 / 0.51 % / 46: совпало; записано tables/m_razvedka_sosedi.csv: 9 строк, 419 с»; после неё реестр 133 и `m_validaciya.csv` 128 строк (те же), строк с «R5» нет. ЗАКРЫТ

## G7 — m_proverka и порчи
CHECK: python3 scripts/diap/m_proverka.py; порчи на копии
EXPECT: все шаги OK (шаг «отчёт» — только из-за параллельной правки сборщика); порчи → НЕ OK
EVIDENCE: 17 шагов из 18 OK (в том числе «отчёт --check» OK, выборочный пересчёт 3 из 247, integr 111 passed); красный `pytest -k test_m_ (быстрые)`: 587 passed, 1 failed (`test_m_otchet_m9b.py::test_p4_real_znak_u_401`). Порчи (`porcha.py`, копия вне git): мера круга 0 подменена — НЕ OK (при прежней и при пересчитанной печати); круг 5 удалён при `K5.md` — НЕ OK «карточки против реестра»; описание изменено + печать пересчитана — НЕ OK «печать расходится с коммитом HEAD»; число в `ITOG_CHESTNYJ.md` — `m_otchet --check` код 1. НЕ ЗАКРЫТ (один красный тест чужого листа)

## G8 — pytest
CHECK: python3 -m pytest tests/diap -q -k "test_m_ and not integr"; -k "test_m_ and integr"
EXPECT: passed
EVIDENCE: «1 failed, 587 passed, 442 deselected in 122.33s» (красный — `test_p4_real_znak_u_401`); integr (`-m integr`): «111 passed, 919 deselected in 1046.96s». НЕ ЗАКРЫТ

## G9 — a_proverka
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: OK
EVIDENCE: 9 шагов из 10 OK; красный «pytest tests/diap -k 'not integr'» (тот же тест); итог «НЕ OK: pytest tests/diap -k 'not integr'», код 1. НЕ ЗАКРЫТ

## G10 — git status
CHECK: git status --short -uall
EXPECT: из моих — только файлы владения
EVIDENCE: из моих изменены `scripts/diap/{a_proverka,m_klyuchi,m_krug,m_krug_tablicy,m_obratnye_vol,m_otbor,m_pechat,m_pereschet,m_perestroit,m_proverka,m_proverka_dop,m_reestr,m_tablicy2,m_ustojch_varianty,m_validaciya,m_vosstanov,m_vybor}.py`, новый `m_razvedka.py`; тесты `test_m_krug5_*.py`, `test_m_mutacii_krug5_integr.py`, правленные `test_a_proverka.py`, `test_m_krug2_oblochka.py`, `test_m_krug3_{pereschet,zamechaniya}.py`, `test_m_krug4_{krug0,proverka}.py`, `test_m_krug_oborot.py`, `test_m_mutacii_integr.py`; данные `reestr_*`, `tables/m_*.csv`, `kartochki/K5_varianty.json`, `vyhod/m/{krug5,validaciya/krug5,pereschet_klyuchej.csv}`, `M7_OTCHET.md`, `M8a_OTCHET.md`, `KAK_PERESOBRAT.md`, `M9a_OTCHET.md`. Файлы листа M9b (`m_itog*.py`, `m_otchet*.py`, `test_m_itog.py`, `test_m_otchet_*.py`, `ITOG/OTCHET_CHESTNYJ*`, `rychagi_vladelca.csv`, `razvedka_do_testa.csv`, `GATES_M9b.md`, `M9b_OTCHET.md`) — не мои (отчёт пересобран моим запуском `m_otchet.py`). Коммит не делался. ЗАКРЫТ
