# GATES_V49 — независимая проверка круга 40 и кандидата AR01 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v49/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=. и python3 -W ignore. Перед G1 один раз: `python3 S/v49/rasch49.py` (кэш S/v49/kesh.pkl). Логи — S/v49/*.log.

G1 Расхождение с автором ≤ 1·10⁻⁶ (9 вариантов, оба исполнения: показатели, без трёх, годы, половины, бумаги)
CHECK: PYTHONPATH=. python3 -W ignore S/v49/sverka49.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pribyl 4.93e-09 (36); pokaz 4.96e-10 (288); bez 4.94e-09 (72); gody 4.9e-10 (252); pol 4.74e-07 (72); tik 1.78e-09 (3060); расхождений > 1e-6: 0» (S/v49/sverka49.log)

G2 Списки сделок против кода автора
CHECK: PYTHONPATH=. python3 -W ignore S/v49/trades49.py
EXPECT: 36 из 36
EVIDENCE: «списки равны: 36 из 36; макс |Δ результата/комиссии| 0» (S/v49/trades49.log)

G3 JSON AR01–AR09 и KARTOCHKA_40.json против таблиц карточки
CHECK: python3 -W ignore S/v49/json49.py | tail -1
EXPECT: расхождений: 0
EVIDENCE: «расхождений: 0» (S/v49/json49.log)

G4 Условия (а)(б)(е), выбор по правилу карточки (прирост без трёх ≥ 0,01), числа задания
CHECK: PYTHONPATH=. python3 -W ignore S/v49/analiz49a.py
EXPECT: открывается AR01; в семействах «размер по σ», «отбор по итогу», «пауза» — никто; числа задания совпали
EVIDENCE: совпало; AR01 условия True / True; AR02 −0,008484 / +0,006465, AR03 −0,0658 / −0,0769, AR06 (лучший отбор) −0,0365 / −0,0378, пауза −0,0517…−0,0940; все «= автору True» (S/v49/analiz49a.log)

G5 Разбор 1: размер по σ — нулевая ставка, равная экспозиция, перестановки множителей, связь σ с результатом
CHECK: PYTHONPATH=. python3 -W ignore S/v49/analiz49b.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_40.md
EVIDENCE: код возврата 0; нулевая ставка S1 1,4425 / 1,4137 / 1,3986, S2 1,2712 / 1,2463 / 1,2301; AR01 при равной экспозиции AR02 1,3486 / 1,1556; перестановки p 0,61 / 0,62; Спирмен +0,364 (p 0,004) / +0,315 (p 0,020) (S/v49/analiz49b.log)

G6 Разбор 2 и 3: отбор по итогу и пауза — результат пропущенных сделок
CHECK: PYTHONPATH=. python3 -W ignore S/v49/analiz49c.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_40.md
EVIDENCE: код возврата 0; AR04 пропущено 13 / 13 прибыльных, 0,942 % против 0,916 %, p 0,96; AR05 9 / 9; AR06 2 / 2; пауза AR07–AR09 3 / 5 / 6 сделок, p 0,36–0,83 (S/v49/analiz49c.log)

G7 Хрупкость AR01, доля капитала, AR01 против AQ08
CHECK: PYTHONPATH=. python3 -W ignore S/v49/analiz49e.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AR01.md
EVIDENCE: код возврата 0; без пяти дней 1,0051 / 0,7525; без трёх бумаг 0,6166 / 0,4275; вход позже 0,2396 / 0,2001; AQ08 при равной экспозиции = AR01 (разность 0,00000) (S/v49/analiz49e.log)

G8 Честность новых полей: ≥ 200 проб на поле, 0 нарушений, контроли > 0
CHECK: PYTHONPATH=. python3 -W ignore S/v49/probes49.py 220
EXPECT: проб 220 у каждого из 8 вариантов полей; нарушений 0; контроль > 0
EVIDENCE: нарушений 0 из 220 у всех восьми; контроль 216 / 220 / 106 / 109 / 104 / 60 / 92 / 81 из 220 (S/v49/probes49.log)

G9 Мутанты в моём коде ловятся сверкой
CHECK: PYTHONPATH=. python3 -W ignore S/v49/mut49.py
EXPECT: правильный код |Δ| < 1e-6; мутанты |Δ| > 1e-6 (допустимые исключения названы)
EVIDENCE: правильный код ≤ 3,97·10⁻¹⁰; med_bez_svoej 0,0028; itog_s_tekushchej 0,2649 / 0,1475; pauza_na_edinicu (k 2) 0,0078; НЕ ловятся: posle_bez_mu (0 в 2 случаях) и pauza_na_edinicu при k 5 / 10 на закрытии t (0) — результат не меняется на данных разработки (названо в VERIFY_KRUG_40.md п. 1) (S/v49/mut49.log)

G10 Сверка хэшей AR01
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AR01
EXPECT: VSE_OK
EVIDENCE: «AR01 True True True ВЕРДИКТ: подтверждено / VSE_OK»

G11 Первая и последняя строки вердикта
CHECK: head -c 40 docs/plany/kontr/pravila/VERIFY_KRUG_40.md; tail -1 docs/plany/kontr/pravila/VERIFY_KRUG_40.md docs/plany/kontr/pravila/VERIFY_AR01.md
EXPECT: «ВЕРДИКТ: подтверждено …» первой строкой круга; последняя строка каждого файла — «ВЕРДИКТ: подтверждено»
EVIDENCE: совпало

G12 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1
EXPECT: пусто; HEAD 4f3b3394d
EVIDENCE: пусто; 4f3b3394d

Реестр: закрыто 12 из 12. Отступление: шаги (д) не считались (по заданию V49 хрупкость AR01 — одной строкой; открываемых вариантов в семействах нет); два мутанта не ловятся (G9).
ВЕРДИКТ: подтверждено — круг 40 и кандидат AR01 воспроизведены моим кодом; числа и выбор автора верны (открывается только AR01); размер по σ, отбор по итогу и пауза прироста сверх веса не дают; прирост AR01 над AQ08 — вес.
