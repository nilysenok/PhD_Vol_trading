# GATES_V33 — независимая проверка круга 26 и S1-кандидатов AD05, AD06, AD08 (07.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v33/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=.

G1 Расхождение с автором ≤ 1·10⁻⁶ (12 вариантов, показатели, годы, половины, бумаги, моменты)
CHECK: PYTHONPATH=. python3 S/v33/sverka33.py AD01,AD02,AD03,AD04,AD05,AD06,AD07,AD08,AD09,AD10,AD11,AD12 all | grep "== "
EXPECT: все максимумы < 1e-6
EVIDENCE: «показатели: чисел 696 макс 5e-08; годы: 336 макс 4.96e-10; половины: 144 макс 4.94e-07, дней не равны 0; бумаги: 5712 макс 2.99e-08; моменты: 336 макс 4.85e-08» (S/v33/sverka33_all.log)

G2 Без трёх лучших дней; условия (а), (б), (е) по стратегиям отдельно, следующий бар
CHECK: PYTHONPATH=. python3 S/v33/bl33.py | grep -E "макс|кандидаты|даты"
EXPECT: расхождение < 1e-6; даты 48 из 48; кандидаты S1: AD01–AD06, AD08; S2: нет
EVIDENCE: «макс |Δ sharpe| 4.93e-10, |Δ sharpe_bez| 3.48e-10, |Δ доля| 6.07e-09; даты 48 из 48; кандидаты S1: [AD01, AD02, AD03, AD04, AD05, AD06, AD08]; S2: []» (S/v33/bl33.log)

G3 Вес и Шарп: расчёт (а) проект, (б) нулевая ставка, (в) ставка на занятую часть; условие 100 % капитала; AD08; годы, три дня, просадка портфеля, шаги (д)
CHECK: PYTHONPATH=. python3 S/v33/razbor33.py; PYTHONPATH=. python3 S/v33/razbor33b.py (разделы 1)
EXPECT: выполняется без ошибок; (б) и (в) не зависят от веса; списки сделок AD05, AD06, AD08 = AC01
EVIDENCE: (а) 0,7906 / 0,9702 / 1,0290; (б) 1,0849 ×3; (в) 1,0659 ×3; наибольшая сумма долей 1,0000 (3,4) и 0,5882 (2,0); списки сделок равны: True ×3; дней с 6–7 сигналами 0 (S/v33/razbor33.log, razbor33b.log; код возврата 0)

G4 Причины провалов: S2 по полосе, одиночный импульс, AD07
CHECK: PYTHONPATH=. python3 S/v33/razbor33b.py (разделы 2–4)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_26.md
EVIDENCE: S/v33/razbor33b.log (S2: средняя сделка до комиссии −0,114…+0,025 %; импульс −0,170…−0,042 %; AD07: добавлено 92, убрано 13, средняя добавленных −0,551 %)

G5 Честность: ≥ 200 проб на поле, 0 нарушений, контроль меняет результат; мутанты ловятся
CHECK: PYTHONPATH=. python3 S/v33/chestnost33.py impuls; ... polosa; MUT=ims_budushchee NEV=25 NNE=25 ... impuls; MUT=impuls_vpered ... impuls
EXPECT: нарушений 0; контроль чужих открытий 200 из 200; мутанты > 0
EVIDENCE: impuls 400 / 0 (контроль 200 из 200, своё закрытие 131 из 200); polosa 400 / 0 (200 из 200; 136 из 200); мутанты ims_budushchee 61 из 100, impuls_vpered 61 из 100

G6 Хэши и вердикты совпадают с текущими
CHECK: cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr && PYTHONPATH=. python3 S/sverka_heshej.py AD05 AD06 AD08
EXPECT: VSE_OK
EVIDENCE: «kod f970a76cd8f1 dannye dff1ea63b614; AD05 True True True ВЕРДИКТ: подтверждено; AD06 True True True ВЕРДИКТ: подтверждено; AD08 True True True ВЕРДИКТ: подтверждено; VSE_OK» (22:4x 07.12.2026)

G7 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git status --short moex_volatility | grep -v out/
EXPECT: пусто
EVIDENCE: пусто на 07.12.2026 (изменений отслеживаемых файлов нет; неотслеживаемые — файлы листов V33 и V34 и kontr/out/)

G8 Запреты: данные ≥ 2022 и out/pravila/vorota/ не читались; сценарии ворот не запускались
CHECK: ручной (команды запретов в журнале запусков не выражаются)
EXPECT: расчёт только на разработке 27.03.2015–30.12.2021 (L.NACH … G_RAZ), в скриптах нет обращений к vorota
EVIDENCE: grep -l vorota S/v33/*.py — пусто
