# GATES_V38 — независимая проверка круга 30 и кандидатов AH04 / S1, AH09 / S1, AH12 / S2 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v38/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=.

G1 Расхождение с автором ≤ 1·10⁻⁶ (12 вариантов AH, показатели, годы, половины, бумаги, моменты)
CHECK: PYTHONPATH=. python3 S/v38/sverka38.py AH01,AH02,AH03,AH04,AH05,AH06,AH07,AH08,AH09,AH10,AH11,AH12 all | grep "== "
EXPECT: все максимумы < 1e-6
EVIDENCE: «показатели: чисел 696 макс 4.93e-08; годы: 336 макс 4.98e-10; половины: 144 макс 5e-07, дней не равны 0; бумаги: 5712 макс 4.99e-09; моменты: 336 макс 4.91e-08» (S/v38/sverka38_all.log)

G2 Без трёх лучших дней; условия (а), (б), (е) по стратегиям отдельно, следующий бар
CHECK: PYTHONPATH=. python3 S/v38/bl38.py | grep -E "совпало|макс|даты|кандидаты"
EXPECT: расхождение < 1e-6; даты 48 из 48; кандидаты S1: AH04, AH09, AH12; S2: AH12
EVIDENCE: «совпало строк 48 из 48; макс |Δ sharpe| 4.57e-10, |Δ sharpe_bez| 4.84e-10, |Δ доля| 4.83e-09; даты 48 из 48; кандидаты S1: [AH04, AH09, AH12]; кандидаты S2: [AH12]» (S/v38/bl38.log); новых кандидатов, не названных автором, нет

G3 Списки сделок против кода автора (бумага, вход, выход, сторона)
CHECK: sh S/v38/trades_run.sh (S/v38/trades38.log)
EXPECT: «с тикером равны: True» во всех 13 сверках
EVIDENCE: 13 из 13 True (AH04 S1 e=0,1: 1716; AH04 S2: 4686; AH01 S1: 1733; AH09 S1 e=0,1: 93; AH09 S2: 180; AH12 S2 e=0,1: 84; AH12 S1: 82; AH05 S1: 859, S2: 1336; AH10 S1: 111)

G4 AH04 S1: шесть показателей, сделки, час, бумаги, годы, лучшие дни (3 / 5 / 10), причина 18 против 6 баров, шаги (д), бутстрап, пессимистичный выход, задержка входа, корреляции, пересечение с днями разрыва
CHECK: PYTHONPATH=. python3 S/v38/razbor38a.py (S/v38/razbor38a.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AH04.md
EVIDENCE: код возврата 0; Шарп 0,7469, без 3 дней 0,6326, без 5 — 0,5689, без 10 — 0,4295; без трёх лучших бумаг 0,026; удержание 3 / 6 / 12 / 18 / 24 / день: цель 37,9 / 49,0 / 58,7 / 63,5 / 65,6 / 68,9 %, средняя до комиссии +0,094 … +0,153 … +0,124 %; шаги (д): (а) 15, (б) 7, (е) 4 из 15; бутстрап [−0,12; 1,53], доля >0,5 — 0,66; выход по закрытию бара цели 0,4282; вход O(b+2) −0,4584; корреляция с AC01 S1 0,061, с AF05 S2 0,038

G5 AH09 S1 и AH12 S2: показатели, добавленные к базе сделки, парный бутстрап запаса, корреляция с базой
CHECK: PYTHONPATH=. python3 S/v38/razbor38b.py (S/v38/razbor38b.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AH09.md, VERIFY_AH12.md
EVIDENCE: код возврата 0; AH09 S1 добавлено 19 / потеряно 5 / общих 74, разность без3 +0,046 [−0,20; +0,27], корреляция 0,844; AH12 S2 добавлена 1 сделка (AFLT 12.03.2020 +3,64 %), разность без3 +0,057 [0,000; +0,176], корреляция 0,971

G6 Причины: S2 `shok` и одиночный дневной выброс
CHECK: PYTHONPATH=. python3 S/v38/razbor38c.py (S/v38/razbor38c.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_30.md
EVIDENCE: код возврата 0; S2 shok: средняя до комиссии +0,013…+0,020 % (e=1), в тренде 97–98 % сигналов; AH05–AH08: вчерашнее движение продолжается (+0,07…+0,29 % за день), средняя до комиссии −0,17…+0,01 %

G7 Честность: ≥ 200 проб на поле, 0 нарушений, контроли меняют результат, мутанты ловятся
CHECK: sh S/v38/ch_run.sh (NEV=100 NNE=20; мутанты NEV=20 NNE=5); S/v38/chestnost38_*.log
EXPECT: нарушений 0; контроли C_* = все; точные проверки S_* = 0 изменений; мутанты > 0
EVIDENCE: shok Z 4536 / 0, сделка 480 / 0, S_b 0 из 200, S_okn1 0 из 200, C_in 200 / 200, C_okn 200 / 200, C_cnt 99 / 99; vchera Z 4560 / 0, сделка 480 / 0, S_D1 0 из 200, C_flag 200 / 200, C_win 200 / 200, C_cnt 92 / 92; ili Z 6840 / 0, сделка 720 / 0, C_gap0 300 / 300, C_cnt 156 / 156; мутанты: shok_okno_s_b 26 из 40, shok_budushchee 899 из 944, ms_budushchee 38 из 948, vchera_den_D 443 из 950, vchera_okno_s_vchera 40 из 40, ili_g_zakrytie 67 из 1425

G8 Хэши VERIFY_AH04 / AH09 / AH12 совпадают с текущими, последняя строка — вердикт
CHECK: PYTHONPATH=. python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/sverka_heshej.py AH04 AH09 AH12
EXPECT: VSE_OK
EVIDENCE: «kod ffb4aad3bfe5 dannye dff1ea63b614; AH04 True True True ВЕРДИКТ: подтверждено; AH09 True True True ВЕРДИКТ: подтверждено; AH12 True True True ВЕРДИКТ: подтверждено; VSE_OK»

G9 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git status --short moex_volatility tests | grep -v out/
EXPECT: пусто
EVIDENCE: пусто на 08.12.2026 04:11 (неотслеживаемые — kontr/out/ и файлы листа V38: VERIFY_KRUG_30.md, VERIFY_AH04.md, VERIFY_AH09.md, VERIFY_AH12.md, GATES_V38.md)

G10 Запреты: данные ≥ 2022 и out/pravila/vorota/ не читались; сценарии ворот не запускались
CHECK: grep -l -E "import .*vorota|from .*vorota|out/pravila/vorota|para_smesh_vorota\.zapusk|vorota_ustoj\.zapusk" S/v38/*.py
EXPECT: пусто; расчёт только на разработке 27.03.2015–30.12.2021 (загрузка dannye_tf.zagruzit("10m", "razrabotka"))
EVIDENCE: grep пусто (код возврата 1)
