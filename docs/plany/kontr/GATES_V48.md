# GATES_V48 — независимая проверка круга 39 и кандидатов AQ01, AQ02, AQ08 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v48/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=. и python3 -W ignore. Перед G1 один раз: `python3 S/v48/rasch48.py` (кэш S/v48/kesh.pkl). Логи — S/v48/*.log.

G1 Расхождение с автором ≤ 1·10⁻⁶ (9 вариантов, оба исполнения: показатели, без трёх, годы, половины, бумаги)
CHECK: PYTHONPATH=. python3 -W ignore S/v48/sverka48.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pribyl 4.73e-09 (36); pokaz 4.93e-10 (288); bez 4.79e-09 (72); gody 4.96e-10 (252); pol 5e-07 (72); tik 4.4e-09 (3060); расхождений > 1e-6: 0» (S/v48/sverka48.log)

G2 Списки сделок против кода автора
CHECK: PYTHONPATH=. python3 -W ignore S/v48/trades48.py
EXPECT: 36 из 36
EVIDENCE: «списки равны: 36 из 36; макс |Δ результата/комиссии| 0» (S/v48/trades48.log)

G3 JSON AQ01–AQ09 и KARTOCHKA_39.json против таблиц карточки
CHECK: python3 -W ignore S/v48/json48.py | tail -1
EXPECT: расхождений: 0
EVIDENCE: «расхождений: 0» (S/v48/json48.log)

G4 Условия (а)(б)(е), выбор по правилу карточки
CHECK: PYTHONPATH=. python3 -W ignore S/v48/analiz48a.py
EXPECT: открываются AQ01; AQ02 (S1, S2); AQ08 (S1, S2); выход в два приёма — никто; числа задания совпадают
EVIDENCE: совпало; «открывается в семействе «бюджет дня»: AQ02», «выход в два приёма»: никто, «вес после исхода»: AQ08; AQ08 − AQ01 без трёх +0.000194 / +0.000063; AQ06 (а) не выполнено (46 / 41) (S/v48/analiz48a.log)

G5 Списки сделок AQ01–AQ09 против AP07 круга 38 (v47)
CHECK: PYTHONPATH=. python3 -W ignore S/v48/analiz48f.py | grep -c "True (.*0.00e+00"
EXPECT: 32 из 36 строк с «True» (AQ06 — False: 46 / 41, 65 / 60); результат = вес × результат AP07, |Δ| 0
EVIDENCE: совпало (AQ06 False во всех четырёх сочетаниях; у остальных |Δ| 0) (S/v48/analiz48f.log)

G6 Разбор 1: бюджет дня — распределение дней, средний вес, нулевая ставка, равная экспозиция
CHECK: PYTHONPATH=. python3 -W ignore S/v48/analiz48b.py; PYTHONPATH=. python3 -W ignore S/v48/analiz48g.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AQ02.md и VERIFY_KRUG_39.md
EVIDENCE: код возврата 0; дни S1 {1: 44, 2: 5, 3: 2}; средний вес 3,625 / 3,036; нулевая ставка AQ01 1,4425, AQ02 1,4564, AQ03 1,4126 (S1); при равной экспозиции AQ02 − AQ01 +0,0047 / −0,0052 (S/v48/analiz48b.log, analiz48g.log)

G7 Разбор 2: выход в два приёма — остаток после U1, доля U2
CHECK: PYTHONPATH=. python3 -W ignore S/v48/analiz48c.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_39.md
EVIDENCE: код возврата 0; остаток AQ04 −0,085 % / +0,167 %, AQ05 −0,270 % / −0,110 %, AQ06 +0,534 % / +0,469 % (S1 / S2); U2 достигнут 43,5–82,1 % (S/v48/analiz48c.log)

G8 Разбор 3: вес после исхода — автокорреляция, AQ08
CHECK: PYTHONPATH=. python3 -W ignore S/v48/analiz48d.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AQ08.md
EVIDENCE: код возврата 0; r +0,151 (p 0,281) и +0,107 (p 0,466); AQ08 меняет вес в 2 днях; нулевая ставка 1,44249 → 1,44249; доля случайных пар не хуже 0,277 / 0,289 (S/v48/analiz48d.log)

G9 Хрупкость AQ02, доля капитала, шаги (д)
CHECK: PYTHONPATH=. python3 -W ignore S/v48/analiz48e.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AQ01/AQ02/AQ08.md
EVIDENCE: код возврата 0; AQ02 без пяти дней 1,0649 / 0,8117; без трёх бумаг 0,6175 / 0,4165; вход позже 0,2319 / 0,1939; одна сделка 22,1 %, день 44,1 % (S1) (S/v48/analiz48e.log)

G10 Честность новых полей: ≥ 200 проб на поле, 0 нарушений, контроли > 0
CHECK: PYTHONPATH=. python3 -W ignore S/v48/probes48.py 220   (≈ 2,5 минуты)
EXPECT: проб 220 у каждого из 8 вариантов полей; нарушений 0; контроль > 0
EVIDENCE: нарушений 0 из 220 у всех восьми; контроль 127 / 141 / 216 / 214 / 217 / 131 / 111 / 114 из 220 (S/v48/probes48.log)

G11 Мутанты в моём коде ловятся сверкой
CHECK: PYTHONPATH=. python3 -W ignore S/v48/mut48.py
EXPECT: правильный код |Δ| < 1e-6; мутанты |Δ| > 1e-6 (кроме AQ02 / S2 / закрытие t, где запас пуст)
EVIDENCE: правильный код ≤ 3,6·10⁻¹⁰; «n_do_otbora» 0,0104 (AQ02 S1); «u2_posle» 0,0032 (AQ04) и 0,101 (AQ06); «posle_svoj_den» 0,0265 (AQ08); «posle_znak» 0,0995 (AQ07); AQ02 / S2 / e0 — 2,7·10⁻¹⁰ (мутант не меняет результат, запас при закрытии t пуст) (S/v48/mut48.log)

G12 Сверка хэшей AQ01, AQ02, AQ08
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AQ01 AQ02 AQ08
EXPECT: VSE_OK
EVIDENCE: «AQ01 True True True ВЕРДИКТ: подтверждено / AQ02 True True True … / AQ08 True True True … / VSE_OK»

G13 Первая и последняя строки вердикта
CHECK: head -c 40 docs/plany/kontr/pravila/VERIFY_KRUG_39.md; tail -1 docs/plany/kontr/pravila/VERIFY_KRUG_39.md docs/plany/kontr/pravila/VERIFY_AQ01.md docs/plany/kontr/pravila/VERIFY_AQ02.md docs/plany/kontr/pravila/VERIFY_AQ08.md
EXPECT: «ВЕРДИКТ: подтверждено …» первой строкой круга; последняя строка каждого файла — «ВЕРДИКТ: подтверждено»
EVIDENCE: совпало (все четыре последние строки — «ВЕРДИКТ: подтверждено»)

G14 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1
EXPECT: пусто; HEAD 25a8be398
EVIDENCE: пусто; 25a8be398

Реестр: закрыто 14 из 14.
ВЕРДИКТ: подтверждено — круг 39 и кандидаты AQ01, AQ02, AQ08 воспроизведены моим кодом; числа и выбор автора верны; прирост AQ02 над AQ01 — рост среднего веса, прирост AQ08 — шум.
