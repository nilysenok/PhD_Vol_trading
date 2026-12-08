# GATES_V47 — независимая проверка круга 38 и кандидата AP07 (запас до цели) (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v47/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=. и python3 -W ignore. Перед G1 один раз: `python3 S/v47/rasch47.py` (кэш S/v47/kesh.pkl).

G1 Расхождение с автором ≤ 1·10⁻⁶ (9 вариантов, оба исполнения: показатели, без трёх, годы, половины, бумаги)
CHECK: PYTHONPATH=. python3 -W ignore S/v47/sverka47.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pribyl 4.84e-09; pokaz 4.78e-10 (288); bez 4.82e-09 (72); gody 4.9e-10 (252); pol 4.98e-07 (72); tik 4.85e-10 (3060); расхождений > 1e-6: 0» (S/v47/sverka47.log)

G2 Списки сделок против кода автора
CHECK: PYTHONPATH=. python3 -W ignore S/v47/trades47.py
EXPECT: 36 из 36
EVIDENCE: «списки равны: 36 из 36; макс |Δ результата/комиссии| 0» (S/v47/trades47.log)

G3 JSON AP01–AP09 и KARTOCHKA_38.json против таблиц карточки
CHECK: python3 -W ignore S/v47/json47.py | tail -1
EXPECT: расхождений: 0
EVIDENCE: «расхождений: 0» (S/v47/json47.log)

G4 Условия (а)(б)(е), выбор по правилу карточки
CHECK: PYTHONPATH=. python3 -W ignore S/v47/analiz47a.py | sed -n 1,14p
EXPECT: кандидат AP07 у S1 (0,9762 / 0,7720 / 60) и S2 (0,8343 / 0,6134 / 55); AP08, AP09 не выше базы; AP01–AP06 — (а) не выполнено
EVIDENCE: совпало; «кандидаты по правилу карточки: S1 [AP07 0.7720], S2 [AP07 0.6134]» (S/v47/analiz47a.log)

G5 Разбор 1: AP05 S1 = S2 (те же сделки)
CHECK: PYTHONPATH=. python3 -W ignore S/v47/analiz47b.py | grep -E "AP05|только"
EXPECT: списки в периоде равны; пересечение с «только S1» 0
EVIDENCE: «AP05 списки в периоде равны: True 29»; «база в периоде: S1 68, S2 63, общих 63; только S1 5»; «AP05 пересечение с только S1: 0» (S/v47/analiz47b.log)

G6 Разбор 2: запас до цели — убранные сделки, парный бутстрап, пороги, e=0, хрупкость, шаги (д)
CHECK: PYTHONPATH=. python3 -W ignore S/v47/analiz47c.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AP07.md
EVIDENCE: код возврата 0; убрано 8 сделок, средняя после комиссии −0,064 %; разность Шарпа S1 +0,0077 [−0,0010; 0,0182], S2 +0,0083 [−0,0008; 0,0190]; e=0: AP07 ≡ база (S/v47/analiz47c.log)

G7 Разбор 3: первый бар рынка — доля нулевых медиан
CHECK: PYTHONPATH=. python3 -W ignore S/v47/analiz47d.py; PYTHONPATH=. python3 -W ignore S/v47/analiz47b.py | head -3
EXPECT: M1 = 0 в 87 % всех дней (как у автора); SBER r1 = 0 в 86 %
EVIDENCE: «все дни данных с M1: 1914, доля M1 == 0: 87.15 %; разработка: 1709, 96.72 %»; «SBER: r1==0 в 1650 (86.2 %)» (S/v47/analiz47d.log, analiz47b.log)

G8 Честность новых полей: ≥ 200 проб на поле, 0 нарушений, контроли > 0
CHECK: PYTHONPATH=. python3 -W ignore S/v47/probes47.py 220   (≈ 18 минут)
EXPECT: проб 220 у каждого из 7 вариантов полей; нарушений 0; контроль > 0
EVIDENCE: нарушений 0 из 220 у всех семи; контроль 92 / 130 / 140 / 77 / 220 / 55 / 123 из 220 (S/v47/probes47.log)

G9 Мутанты в моём коде ловятся сверкой
CHECK: PYTHONPATH=. python3 -W ignore S/v47/mut47.py
EXPECT: правильный код |Δ| < 1e-6; мутанты |Δ| > 1e-6
EVIDENCE: правильный код ≤ 3,4·10⁻¹⁰; «zapas_close» 0,477 (AP07 S1 e1); «pered_bez_sqrt» 0,057 (AP05) и 0,139 (AP04) (S/v47/mut47.log)

G10 Сверка хэшей AP07
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AP07
EXPECT: VSE_OK
EVIDENCE: «AP07 True True True ВЕРДИКТ: подтверждено / VSE_OK»

G11 Первая и последняя строки вердикта
CHECK: head -c 40 docs/plany/kontr/pravila/VERIFY_KRUG_38.md; tail -1 docs/plany/kontr/pravila/VERIFY_KRUG_38.md; tail -1 docs/plany/kontr/pravila/VERIFY_AP07.md
EXPECT: «ВЕРДИКТ: подтверждено …» / «ВЕРДИКТ: подтверждено» / «ВЕРДИКТ: подтверждено»
EVIDENCE: совпало (последняя строка заканчивается «\n» без хвоста)

Реестр: закрыто 11 из 11.
ВЕРДИКТ: подтверждено — круг 38 и кандидат AP07 (запас до цели 0,3 %) воспроизведены моим кодом; числа и выбор автора верны; прирост AP07 над базой незначим.
