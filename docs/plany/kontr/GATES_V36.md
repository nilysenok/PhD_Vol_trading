# GATES_V36 — независимая проверка круга 28 и S2-кандидата AF05 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v36/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=.

G1 Расхождение с автором ≤ 1·10⁻⁶ (12 вариантов AF, показатели, годы, половины, бумаги, моменты)
CHECK: PYTHONPATH=. python3 S/v36/sverka36.py AF01,AF02,AF03,AF04,AF05,AF06,AF07,AF08,AF09,AF10,AF11,AF12 all | grep "== "
EXPECT: все максимумы < 1e-6
EVIDENCE: «показатели: чисел 696 макс 4.99e-08; годы: 336 макс 4.87e-10; половины: 144 макс 4.98e-07, дней не равны 0; бумаги: 5712 макс 4.62e-09; моменты: 336 макс 4.41e-08» (S/v36/sverka36_all.log; хвостовая ошибка AttributeError ALT_STAT после печати исправлена в moy36.py)

G2 Без трёх лучших дней; условия (а), (б), (е) по стратегиям отдельно, следующий бар
CHECK: PYTHONPATH=. python3 S/v36/bl36.py | grep -E "макс|кандидаты|даты|AF02 S2|AF05 S2"
EXPECT: расхождение < 1e-6; даты 48 из 48; кандидатов S2: AF05
EVIDENCE: «макс |Δ sharpe| 4.58e-10, |Δ sharpe_bez| 4.75e-11, |Δ доля| 1.27e-08; даты 48 из 48; кандидаты S1: [AF01…AF08]; кандидаты S2: [AF05]; AF02 S2 без3 0.498850; AF05 S2 0.7325 / 0.528808 / 83» (S/v36/bl36.log)

G3 Списки сделок против кода автора (бумага, вход, выход, сторона)
CHECK: PYTHONPATH=. python3 S/v36/trades36.py AF05 {0,1} S2; AC01 {0,1} S1; AF09 {0,1} S1/S2 (S/v36/trades36.log)
EXPECT: «с тикером равны: True»
EVIDENCE: 8 из 8 True (AF05 S2 83 = 83 при e=0 и 1; AC01 S1 79 = 79; AF09 S1 10 = 10; S2 17 = 17)

G4 AF05 S2: шесть показателей, годы, без трёх лучших бумаг, три лучших дня, без 4 и 5 дней, средняя сделка, шаги (д), пересечение с S1 AC01 (64 общие), корреляция, бутстрап
CHECK: PYTHONPATH=. python3 S/v36/razbor36a.py (вывод — S/v36/razbor36a.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AF05.md
EVIDENCE: код возврата 0; Шарп 0,7325, без 3 дней 0,5288, без 4 — 0,4691, без 5 — 0,4124; общих 64; корреляция 0,721; шаги (д): (а) 11, (б) 5, (е) 4 из 12; бутстрап [0,19; 1,38], доля > 0,5 — 0,82

G5 Причины: окно 60 (AF04, AF07) и подтверждение (AF09–AF12)
CHECK: PYTHONPATH=. python3 S/v36/razbor36b.py (S/v36/razbor36b.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_28.md
EVIDENCE: код возврата 0; окно 60: общих 48, только z20 31 (+24,6 п.п.), только z60 18 (−31,4 п.п.); подтверждение AF09 S1: 79 → 37 цель / 32 против / 10 прошли

G6 Честность: ≥ 200 проб на поле, 0 нарушений, контроли меняют результат, мутанты ловятся
CHECK: PYTHONPATH=. python3 S/v36/chestnost36.py doh (NEV=100 NNE=100); … podtv (NEV=100); MUT=doh_s_D NEV=25 NNE=25 … doh; MUT=podtv_budushchee NEV=25 … podtv; chestnost36_ctl.py
EXPECT: нарушений 0; контроли > 0; мутанты > 0
EVIDENCE: doh 400 / 0 (контроли: чужие 200/200, окно 169/200, своё 31/200, замена открытия закрытием D−1 200/200), мутант 44 из 100; podtv 800 / 0 (контроли 446/446), мутант 32 из 200 (S/v36/chestnost36_*.log)

G7 Хэши VERIFY_AF05.md совпадают с текущими, последняя строка — вердикт
CHECK: PYTHONPATH=. python3 S/sverka_heshej.py AF05
EXPECT: VSE_OK
EVIDENCE: «kod 0369fe175a54 dannye dff1ea63b614; AF05 True True True ВЕРДИКТ: подтверждено; VSE_OK»

G8 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git status --short moex_volatility tests | grep -v out/
EXPECT: пусто
EVIDENCE: пусто на 08.12.2026 01:25 (неотслеживаемые — kontr/out/ и файлы листа V36: VERIFY_KRUG_28.md, VERIFY_AF05.md, GATES_V36.md)

G9 Запреты: данные ≥ 2022 и out/pravila/vorota/ не читались; сценарии ворот не запускались
CHECK: grep -l -E "import .*vorota|from .*vorota|out/pravila/vorota|para_smesh_vorota\.zapusk|vorota_ustoj\.zapusk" S/v36/*.py
EXPECT: пусто; расчёт только на разработке 27.03.2015–30.12.2021 (загрузка dannye_tf.zagruzit("10m", "razrabotka"))
EVIDENCE: grep пусто (код возврата 1)
