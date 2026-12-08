# GATES_V45 — независимая проверка круга 36 и вариантов AN01, AN02 (ограничение сделки долей оборота) (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v45/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=. и python3 -W ignore. Перед G1 один раз: `python3 S/v45/rasch45.py` (кэш S/v45/kesh.pkl).

G1 Расхождение с автором ≤ 1·10⁻⁶ (11 вариантов, оба исполнения: показатели, без трёх, годы, половины, бумаги)
CHECK: PYTHONPATH=. python3 -W ignore S/v45/sverka45.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений 0
EVIDENCE: «pokaz: 396 макс 4.9e-09; bez: 88 макс 2.86e-08; gody: 308 макс 4.98e-10; pol: 88 макс 4.92e-07; tik: 3740 макс 4.98e-09; расхождений > 1e-6: 0» (S/v45/sverka45.log)

G2 Списки сделок против кода автора
CHECK: PYTHONPATH=. python3 -W ignore S/v45/trades45.py
EXPECT: 44 из 44
EVIDENCE: «списки равны (дата входа, сторона): 44 из 44; макс |Δ результата/комиссии| 1.81e-15» (S/v45/trades45.log)

G3 JSON AN01–AN11 и KARTOCHKA_36.json против таблиц карточки; составы
CHECK: PYTHONPATH=. python3 -W ignore S/v45/json45.py | tail -1
EXPECT: расхождений: 0
EVIDENCE: «расхождений: 0» (S/v45/json45.log)

G4 Условия (а)(б)(е), выбор по правилу карточки
CHECK: PYTHONPATH=. python3 -W ignore S/v45/summa45.py | tail -9
EXPECT: S1 — AN01, AN02 выполняют; S2 — ни один из AN01–AN03; кандидатов выше базы в семействах ATR, σ, «чистый» разрыв нет
EVIDENCE: «S1 razryv_dolya_oborota выполняют: ['AN01', 'AN02']; S2 …: []; кандидаты выше базы — [] в трёх семействах у обеих стратегий» (S/v45/summa45.log). Совпадает с автором.

G5 Ограничение оборота: m, постоянный вес, нулевая ставка, корреляция, перестановки (1000)
CHECK: PYTHONPATH=. python3 -W ignore S/v45/analiz45a.py; PYTHONPATH=. python3 -W ignore S/v45/analiz45b.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_36.md, п. 3
EVIDENCE: код возврата 0; AN01 S1: AL01 1,3014 → постоянный вес 1,1293 → AN 0,9342, p перестановок 0,27; S2 1,0952 → 0,8997 → 0,7003, p 0,20; корреляция m с результатом сделки не значима (p ≥ 0,24) (S/v45/analiz45a.log, analiz45b.log, opred45.log)

G6 Таблица капитал × доля, 90 % Шарпа, оборот по годам
CHECK: PYTHONPATH=. python3 -W ignore S/v45/analiz45d.py (повторно выполняет analiz45c.py)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_36.md, п. 4–5
EVIDENCE: код возврата 0; 90 % при 25 % оборота — 2,26 (S1) / 2,01 (S2) / 2,16 (пара) млн руб.; медиана оборота первого бара 0,35 → 0,81 → 0,55 млн (2015 → 2020 → 2021); таблица — S/v45/tablica45.csv

G7 Разбор ATR, устойчивой σ, «чистого» разрыва
CHECK: PYTHONPATH=. python3 -W ignore S/v45/analiz45e.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_36.md, п. 6
EVIDENCE: код возврата 0; AN07 S1 добавлено 85 сделок со средней −0,69 % (p 0,001); AN10 убирает 15 сделок со средней +0,74 % (S/v45/analiz45e.log)

G8 Хрупкость и шаги (д) AN01, AN02, бутстрап, сумма долей
CHECK: PYTHONPATH=. python3 -W ignore S/v45/analiz45f.py
EXPECT: выполняется без ошибок; сумма долей ≤ 100 %; числа внесены в VERIFY_AN01.md, VERIFY_AN02.md
EVIDENCE: код возврата 0; наибольшая сумма долей 25,44 % (AN01 S1), 19,00 % (AN02 S1); без пяти лучших дней S1 0,5300 / 0,4289 (S/v45/analiz45f.log)

G9 Честность новых полей: ≥ 200 проб Z и C на поле, 0 нарушений, контроли срабатывают, мутанты ловятся
CHECK: PYTHONPATH=. python3 -W ignore S/v45/probes45.py; PYTHONPATH=. python3 -W ignore S/v45/ili45.py
EXPECT: проб Z 250 — нарушений 0 у всех полей; контроль C срабатывает; мутанты пойманы
EVIDENCE: см. VERIFY_KRUG_36.md, п. 7 (S/v45/probes45.log, probes45b.log — последние три поля, ili45.log). Первый прогон probes45.py на мутанте `za_diapazon` упал (мутант не даёт решений) — доработано; поля `za_diapazon` досчитаны отдельным запуском.

G10 Хэши и последние строки VERIFY_AN01.md, VERIFY_AN02.md
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AN01 AN02
EXPECT: VSE_OK
EVIDENCE: «kod b0e69f39583c dannye dff1ea63b614; AN01 True True True ВЕРДИКТ: подтверждено; AN02 True True True ВЕРДИКТ: подтверждено; VSE_OK»

Реестр: закрыто 10 из 10.
