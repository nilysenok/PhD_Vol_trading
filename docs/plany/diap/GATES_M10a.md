# GATES — M10a, круг 6 честного отбора и п. 1.4 по значениям параметров, kodir, 05.12.2026 (16:32 → 17:27 по `date`)

Реестр: **закрыто 8 из 8; ABANDON: 0; pending: 0.** Оговорка к G6: красный один шаг `pytest -k test_m_` из-за теста чужого листа (допускается заданием), подробности — в EVIDENCE G6 и `M10a_OTCHET.md`.

## G1 — хэши шести описаний K6 = хэши строк разведки (R5-02, R5-03, R5-04, R5-05, R5-9, R5-10)
CHECK: python3 -m pytest tests/diap/test_m_krug6_sostav.py -q; вывод хэшей `K.spisok_variantov(K.zagruzit_kartochku("K6"))`
EXPECT: passed; 601 19ff99dbf8ec0e48, 602 5a71633de717609b, 603 9731f942a2f97723, 604 323c4192d7269790, 605 5284a48928d8e35a, 606 3feb1e34222a1fb4
EVIDENCE: «12 passed»; вывод: 601 S6 19ff99dbf8ec0e48; 602 S6 5a71633de717609b; 603 S6 9731f942a2f97723; 604 S6 323c4192d7269790; 605 S5 5284a48928d8e35a; 606 S6 3feb1e34222a1fb4 — равны хэшам строк R5-02…R5-10 таблицы разведки (тест `test_m_krug6_hashi_kak_v_razvedke`). ЗАКРЫТ

## G2 — валидация K6 на 2018–2021 сходится с карточкой (Шарп до 0,005, экспозиция до 0,01 п. п., входы точно; все шесть)
CHECK: python3 scripts/diap/m_krug.py --kartochka K6 --krug 6 --period validaciya; сверка со столбцами «Шарп / экспозиция / входов» K6.md
EXPECT: код 0; шесть из шести совпали
EVIDENCE: «валидация 2018–2021: вариантов 6, к счёту 6 … готово за 277 с, строк добавлено 6», код 0; Δ Шарпа +0,0002 / −0,0001 / +0,0002 / −0,0005 / −0,0001 / −0,0003; Δ экспозиции +0,0037 / +0,0006 / −0,0038 / −0,0013 / +0,0029 / +0,0021 п. п.; входы 46 / 45 / 58 / 46 / 27 / 133 — равны; `m_validaciya.csv` 134 строки. ЗАКРЫТ (расхождений нет)

## G3 — круг 6: код 0, 6 строк круга 6, повтор «к счёту 0», прежние 133 строки реестра побайтно прежние
CHECK: python3 scripts/diap/m_krug.py --kartochka K6 --krug 6; повтор; сравнение с `git show HEAD:docs/plany/diap/reestr_popytok.csv`
EXPECT: код 0; реестр 139 строк (140 с заголовком); повтор «вариантов 6, к счёту 0»; HEAD — префикс
EVIDENCE: «вариантов 6, к счёту 6 … готово за 359 с», код 0; реестр 139 строк, печать 139; `prefiks.py`: «reestr_popytok.csv строк HEAD 134 сейчас 140 префикс: True; reestr_pechat.csv строк HEAD 134 сейчас 140 префикс: True»; повтор теста: «вариантов 6, к счёту 0 … готово за 6 с»; повтор валидации: «к счёту 0, строк добавлено 0». ЗАКРЫТ

## G4 — устойчивость пересобрана
CHECK: python3 scripts/diap/m_ustojch.py; … --otchet; … --check
EXPECT: коды 0; `--check` → OK
EVIDENCE: `m_ustojch.py`: «разность с реестром 0.000e+00, записано 8 таблиц, 14 с», код 0; `--otchet`: «записан M7_OTCHET.md», код 0; `--check`: «разность с реестром 0.000e+00 … OK», код 0; таблицы и M7_OTCHET.md побайтно прежние (лучшая и выбранная пары не изменились). ЗАКРЫТ

## G5 — п. 1.4 по значениям параметров: 2 × 17 × 4 строк-пар на комиссию, сводка; тест на синтетике и мутация «год Y в окне до Y»
CHECK: python3 scripts/diap/m_parametry_god.py --processy 3; python3 -m pytest tests/diap/test_m_parametry_god.py -q
EXPECT: m_sovpadenie_parametrov.csv — 2 стратегии × 17 бумаг × 4 года на комиссию (136 пар), сводка по параметрам и строка «все параметры совпали»; passed
EVIDENCE: «сверка Шарпов с таблицей M1: макс. разность 5.00e-07; записано: пар 272, строк 4760 и 74, 142 с»; по `groupby(стратегия, комиссия)` — по 68 пар «бумага × год» у каждой из 4 групп (2 стратегии × 2 комиссии = 272 пары), в сводке строка `vse_parametry_sovpali` для каждой группы (0 из 68); «7 passed» (синтетика 3 × 3 с заданными лучшими; мутация «год Y в окне до Y» меняет выбор прошлого и ловится; условный параметр; шкала; сверка с M1). ЗАКРЫТ

## G6 — полная проверка
CHECK: python3 scripts/diap/m_proverka.py --processy 2 --limit 3000
EXPECT: все шаги OK, кроме, возможно, «отчёт» и «pytest» из-за параллельной правки сборщика (тогда упавшие тесты названы поимённо и все — test_m_otchet*/test_m_itog*)
EVIDENCE: 16 из 17 шагов OK (E1; реестр 139 строк, печать на HEAD — начало нынешней; прежние байты таблиц; карточки 6 кругов, 134 варианта; реестр из частей 134 строки, разность 0; 11 таблиц побайтно; мера и планка 273 строки; ключи; подтверждения 247 + выборочный пересчёт 3 из 247; даты; круг 0 — 4,99e-07; M1 ×2; устойчивость M7; отчёт --check; integr 111 passed, 555 с). Красный один: `pytest -k test_m_` — «1 failed, 645 passed»: `tests/diap/test_m_otchet_m10b.py::test_p8_otchet_a_reshenie_vladeltsa_i_podpis_shaga` — файл `test_m_otchet*` листа M10b, не мой. ЗАКРЫТ (с названной оговоркой, допускаемой заданием)

## G7 — тесты листа и соседние
CHECK: python3 -m pytest tests/diap -q -k "test_m_ and not integr and not otchet and not itog"
EXPECT: passed
EVIDENCE: «421 passed, 631 deselected in 58.97s». ЗАКРЫТ

## G8 — в git status только файлы владения
CHECK: git status --short -uall
EXPECT: из моих — только файлы владения листа
EVIDENCE: мои: `GATES_M10a.md`, `M10a_OTCHET.md`, `kartochki/K6_varianty.json`, `reestr_popytok.csv`, `reestr_pechat.csv`, `tables/m_krug6_varianty.csv`, `m_pary.csv`, `m_validaciya.csv`, `m_sovpadenie_parametrov.csv`, `m_sovpadenie_parametrov_svodka.csv`, `scripts/diap/m_parametry_god.py`, `tests/diap/test_m_krug6_sostav.py`, `test_m_parametry_god.py`, `vyhod/m/krug6/`, `vyhod/m/validaciya/krug6/` (других путей под `vyhod/m` нет). Остальное в статусе (`m_otchet*`, `m_itog*`, их тесты, `ITOG_CHESTNYJ.md`, `OTCHET_*`, `rychagi_vladelca.csv`, `l9_glavnoe.py`, `l9_stavka.py`, `GATES_M10b.md`, `M10b_OTCHET.md`, `krugi/ch5_chisla.md`) — лист M10b и дирижёр. ЗАКРЫТ

## ABANDON
(нет)
