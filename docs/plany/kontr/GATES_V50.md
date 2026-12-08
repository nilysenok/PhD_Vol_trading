# GATES_V50 — независимая проверка круга 41 и кандидата AS08 / S2 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v50/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=. и python3 -W ignore. Перед G1 один раз: `python3 S/v50/rasch50.py` (кэш S/v50/kesh.pkl). Логи — S/v50/*.log.

G1 Расхождение с автором ≤ 1·10⁻⁶ (9 вариантов, оба исполнения: показатели, без трёх, годы, половины, бумаги)
CHECK: PYTHONPATH=. python3 -W ignore S/v50/sverka50.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pribyl 4.93e-09 (36); pokaz 4.94e-09 (288); bez 4.5e-09 (72); gody 5e-10 (252); pol 4.91e-07 (72); tik 4.9e-09 (3060); расхождений > 1e-6: 0» (S/v50/sverka50.log)

G2 Списки сделок против кода автора (AR01 + AS01–AS09)
CHECK: PYTHONPATH=. python3 -W ignore S/v50/trades50.py
EXPECT: 40 из 40
EVIDENCE: «списки равны: 40 из 40; макс |Δ результата/комиссии| 0» (S/v50/trades50.log)

G3 JSON AS01–AS09 и KARTOCHKA_41.json против таблиц карточки
CHECK: python3 -W ignore S/v50/json50.py | tail -1
EXPECT: расхождений: 0
EVIDENCE: «расхождений: 0» (S/v50/json50.log)

G4 Условия (а)(б)(е), выбор по правилу карточки (прирост без трёх ≥ 0,01 над 1,1406 / 0,8988), числа задания
CHECK: PYTHONPATH=. python3 -W ignore S/v50/analiz50a.py
EXPECT: открывается AS08 только у S2; у S1 и в семействах порога по классу σ и по собственной истории — никто; числа задания совпали
EVIDENCE: совпало; AS08 S2 +0,0531 (условия True), S1 −0,0747; AS07 −0,1562 / −0,0234; AS09 −0,2653 / −0,2725 (S2 49 сделок); AS01–AS03 и AS04–AS06 ниже; все «= заданию True» (S/v50/analiz50a.log)

G5 Разбор 1 и 2: добавленные / убранные сделки порогов по классу σ и `kvantil`, связь σ с результатом, причины убранных
CHECK: PYTHONPATH=. python3 -W ignore S/v50/analiz50b.py; PYTHONPATH=. python3 -W ignore S/v50/analiz50d.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_41.md
EVIDENCE: код возврата 0; Спирмен +0,365 (p 0,004) / +0,315 (p 0,019); AS01 добавлено 12 / 10 (−0,841 / −0,679 %), AS02 7 коротких (−1,335 %); AS03 убрано 26 / 24 (+0,467 / +0,449 %); `kvantil` AS04 добавлено 183 / 185 (−0,205 / −0,185 %), убрано 18 / 13 (+1,6 / +1,7 %), из них день с > 5 сигналов 15 / 13 (S/v50/analiz50b.log, analiz50d.log)

G6 Разбор 3: сделки цели по классу σ, значимость прироста (парный бутстрап, перестановки), AS07 / AS08 / AS09
CHECK: PYTHONPATH=. python3 -W ignore S/v50/analiz50d.py; python3 -W ignore S/v50/analiz50h.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_41.md и VERIFY_AS08.md
EVIDENCE: код возврата 0; AS08 S2: Δ без трёх +0,0531 [+0,010; +0,103], P(Δ ≤ 0) 0,007, перестановки p 0,017, сделок 6 улучшили / 0 ухудшили; S1: AFLT 12.03.2020 +3,64 → −1,61 %; AS07 S2 сумма доходности дней 0,0597 → 0,0671 при Шарпе без трёх 0,8754 (S/v50/analiz50d.log, analiz50h.log)

G7 Хрупкость AS08 / S2, соседи по цели 0,55 / 0,6 / 0,7, перестановочный контроль класса (1000)
CHECK: PYTHONPATH=. python3 -W ignore S/v50/analiz50c.py; python3 -W ignore S/v50/analiz50f.py; python3 -W ignore S/v50/analiz50g.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AS08.md
EVIDENCE: код возврата 0; S2 без трёх против AR01: 0,55 +0,0138, 0,60 +0,0268, 0,65 +0,0531, 0,70 −0,0439, 0,75 −0,0234; без пяти дней 0,8116; без трёх бумаг 0,5052 / без трёх дней 0,2238; вход позже 0,2724 / −0,1281; перестановки класса p 0,229 (S1 0,201); при равной экспозиции остаток +0,0313 / +0,0468 (S/v50/analiz50c.log, analiz50f.log, analiz50g.log)

G8 Честность новых полей: ≥ 200 проб на поле, 0 нарушений, контроль > 0
CHECK: PYTHONPATH=. python3 -W ignore S/v50/probes50.py 220
EXPECT: проб 220 у каждого из 6 вариантов полей; нарушений 0; контроль > 0
EVIDENCE: нарушений 0 из 220 у всех шести; контроль 213 / 212 / 16 / 26 / 219 / 214 из 220 (S/v50/probes50.log)

G9 Мутанты в моём коде ловятся сверкой
CHECK: PYTHONPATH=. python3 -W ignore S/v50/mut50.py
EXPECT: правильный код |Δ| < 1e-6; мутанты |Δ| > 1e-6 (допустимые исключения названы)
EVIDENCE: правильный код ≤ 4,7·10⁻¹⁰; 14 из 16 мутантов ловятся (≥ 0,0054); НЕ ловятся: kv_ne_strogo (0 в 2 случаях — равных значений |g| нет) и zapas_do_bazovoj_celi на AS07 / S1 / закрытие t (0) — названо в VERIFY_KRUG_41.md п. 1 (S/v50/mut50.log)

G10 Сверка хэшей AS08
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AS08
EXPECT: VSE_OK
EVIDENCE: «AS08 True True True ВЕРДИКТ: подтверждено / VSE_OK»

G11 Первая и последняя строки вердикта
CHECK: head -c 40 docs/plany/kontr/pravila/VERIFY_KRUG_41.md; tail -1 docs/plany/kontr/pravila/VERIFY_KRUG_41.md docs/plany/kontr/pravila/VERIFY_AS08.md
EXPECT: «ВЕРДИКТ: подтверждено …» первой строкой круга; последняя строка каждого файла — «ВЕРДИКТ: подтверждено»
EVIDENCE: совпало

G12 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1
EXPECT: пусто; HEAD 61186b6f3
EVIDENCE: пусто; 61186b6f3

Реестр: закрыто 12 из 12. Отступления: шаги (д) считались только для цели `cel_sigma` (по заданию — соседи 0,55 / 0,6 / 0,7); для `porog_sigma` и `kvantil` не считались (открываемых вариантов нет); два мутанта не ловятся (G9).
ВЕРДИКТ: подтверждено — круг 41 и кандидат AS08 / S2 воспроизведены моим кодом; числа и выбор автора верны (открывается только AS08 у S2, +0,0531; у S1 и в других семействах никто); прирост S2 — шесть сделок и три добавленных, значим по парным тестам (p 0,007–0,017), но не отличим от случайной раздачи дальней цели (p 0,23), обрывается при цели 0,70 и не переносится на вход на бар позже.
