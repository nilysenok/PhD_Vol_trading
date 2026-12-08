# GATES_V51 — независимая проверка круга 42 и кандидатов AT03 / S1, AT01 / S2 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v51/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=. и python3 -W ignore. Перед G1 один раз: `python3 S/v51/rasch51.py` (кэш S/v51/kesh.pkl). Логи — S/v51/*.log.

G1 Расхождение с автором ≤ 1·10⁻⁶ (9 вариантов, оба исполнения: показатели, без трёх, годы, половины, бумаги)
CHECK: PYTHONPATH=. python3 -W ignore S/v51/sverka51.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pribyl 4.31e-09 (36); pokaz 4.95e-10 (288); bez 4.41e-09 (72); gody 4.96e-10 (252); pol 4.94e-07 (72); tik 1.88e-09 (3060); расхождений > 1e-6: 0» (S/v51/sverka51.log)

G2 Списки сделок против кода автора (AR01 + AT01–AT09)
CHECK: PYTHONPATH=. python3 -W ignore S/v51/trades51.py
EXPECT: 40 из 40
EVIDENCE: «списки равны: 40 из 40; макс |Δ результата/комиссии| 0» (S/v51/trades51.log)

G3 JSON AT01–AT09 и KARTOCHKA_42.json против таблиц карточки
CHECK: python3 -W ignore S/v51/json51.py | tail -1
EXPECT: расхождений: 0
EVIDENCE: «расхождений: 0» (S/v51/json51.log)

G4 Условия (а)(б)(е), выбор по правилу карточки (тормоз — отношение доходность / просадка выше базы; отрасль, объём — прирост без трёх ≥ 0,01), числа задания, AT02 / S2 против базы
CHECK: PYTHONPATH=. python3 -W ignore S/v51/analiz51a.py
EXPECT: тормоз — AT03 у S1, AT01 у S2; отрасль и объём — никто; числа задания совпали
EVIDENCE: совпало (18 строк «= заданию True», 0 «False»); S1 AT03 0,606393 (AT01 0,588562, AT02 0,584552 = базе); S2 AT01 0,506527 (AT02 0,487840 = базе 0,487840; AT03 0,402144); отрасль и объём — никто (S/v51/analiz51a.log)

G5 Разбор 1: дни тормоза, результат тормозных дней, зависимость от пути, порог 0,5…3,0, ×0,25 / 0,5 / 0,75, острие AT03 / S1, равенство AT02 и AR01
CHECK: PYTHONPATH=. python3 -W ignore S/v51/analiz51b.py; PYTHONPATH=. python3 -W ignore S/v51/analiz51g.py; PYTHONPATH=. python3 -W ignore S/v51/analiz51h.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_42.md
EVIDENCE: код возврата 0; дней тормоза 30 / 16 (AT01), 0 / 0 (AT02), 20 / 23 (AT03); тормозные дни прибыльны (+0,823 / +0,627 / +0,646 / +0,948 % на ед. веса); AT03 / S1: d 0,99997 → −0,0945, d 1,0 → +0,0218; S2: AT01 выходит из тормоза 2020-03-24 (П 0,974), AT03 остаётся (1,058) (S/v51/analiz51b.log, analiz51g.log, analiz51h.log)

G6 Разбор 2 и 3: отрасль (пропущенные против оставленных), вчерашний объём (группы ρ)
CHECK: PYTHONPATH=. python3 -W ignore S/v51/analiz51d.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_42.md
EVIDENCE: код возврата 0; AT04 S1 пропущено 16 (+1,308 %) против 44 (+0,781 %), p 0,884; Спирмен ρ–результат −0,005 (p 0,969) / +0,004 (p 0,975) (S/v51/analiz51d.log)

G7 Хрупкость AT03 / S1 и AT01 / S2, перестановочный контроль тормоза (2000), равная экспозиция, доля капитала
CHECK: PYTHONPATH=. python3 -W ignore S/v51/analiz51c.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AT03.md и VERIFY_AT01.md
EVIDENCE: код возврата 0; без пяти дней 0,9155 / 0,7086; без трёх бумаг 0,5326 / 0,3896; вход позже 0,2063 / 0,1722; p перестановок 0,409 / 0,370; доля капитала в дне 45,9 / 44,1 % (S/v51/analiz51c.log)

G8 Чувствительность к прочтению «просадки ряда» и запас до границ
CHECK: PYTHONPATH=. python3 -W ignore S/v51/analiz51e.py; PYTHONPATH=. python3 -W ignore S/v51/analiz51f.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_42.md
EVIDENCE: код возврата 0; просадка портфеля — тормоз не срабатывает у AT03 и AT01 / S2 (отношение = базе); зазоры П от порога от 2,6·10⁻⁵ до 0,016 п.п. (S/v51/analiz51e.log, analiz51f.log)

G9 Честность новых полей: ≥ 200 проб на поле, 0 нарушений, контроль > 0
CHECK: PYTHONPATH=. python3 -W ignore S/v51/probes51.py 220
EXPECT: проб 220 у каждого из 6 вариантов полей; нарушений 0; контроль > 0
EVIDENCE: нарушений 0 из 220 у всех шести; контроль 182 / 181 / 220 / 220 / 218 / 86 из 220 (П(D-1): 219 / 219); мутанты-заглядывания ловятся (89 / 42, 169 / 122, 6 из 220 при 1,5 %) (S/v51/probes51.log, probes51_mut.log)

G10 Мутанты в моём коде ловятся сверкой
CHECK: PYTHONPATH=. python3 -W ignore S/v51/mut51.py
EXPECT: правильный код |Δ| < 1e-6; мутанты |Δ| > 1e-6 (допустимые исключения названы)
EVIDENCE: правильный код ≤ 4,9·10⁻¹⁰; 22 из 30 мутантов ловятся (≥ 0,039); НЕ ловятся 8 граничных («>» вместо «≥» у тормоза, z, ρ; |z| без знака на AT05 / S1; медиана с вчерашним днём на AT09 / S1) — названо в VERIFY_KRUG_42.md п. 1 (S/v51/mut51.log)

G11 Сверка хэшей AT01, AT03
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AT01 AT03
EXPECT: VSE_OK
EVIDENCE: «AT01 True True True ВЕРДИКТ: подтверждено / AT03 True True True ВЕРДИКТ: подтверждено / VSE_OK»

G12 Первая и последняя строки вердикта
CHECK: head -c 40 docs/plany/kontr/pravila/VERIFY_KRUG_42.md; tail -1 docs/plany/kontr/pravila/VERIFY_KRUG_42.md docs/plany/kontr/pravila/VERIFY_AT01.md docs/plany/kontr/pravila/VERIFY_AT03.md
EXPECT: «ВЕРДИКТ: подтверждено …» первой строкой круга; последняя строка каждого файла — «ВЕРДИКТ: подтверждено»
EVIDENCE: совпало

G13 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1
EXPECT: пусто; HEAD bd40d2325
EVIDENCE: пусто; bd40d2325

Реестр: закрыто 13 из 13. Отступления: шаги (д) для `otrasl_odin` и `vchera_obem` не считались (открываемых вариантов нет); 8 граничных мутантов не ловятся (G10); проба тормоза при пороге 0,3 % слепа к заглядыванию (G9).
ВЕРДИКТ: подтверждено — круг 42 и кандидаты AT03 / S1, AT01 / S2 воспроизведены моим кодом; числа и выбор автора верны (тормоз: AT03 у S1, AT01 у S2; отрасль и объём — никто); уточнение: AT02 / S2 равен базе, не выше; прирост отношения не отличим от случайных половинных дней (p 0,41 / 0,37), знак меняется при соседних порогах, AT03 / S1 держится на зазоре 2,6·10⁻⁵ п.п.
