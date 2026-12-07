# GATES_V32 — независимая проверка круга 25 и S1-кандидатов AC01, AC12 (07.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v32/)

G1 Расхождение с автором ≤ 1·10⁻⁶ (12 вариантов, показатели, годы, половины, бумаги, моменты)
CHECK: cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr && PYTHONPATH=. python3 S/v32/sverka32.py AC01,AC02,AC03,AC04,AC05,AC06,AC07,AC08,AC09,AC10,AC11,AC12 all | grep "макс"
EXPECT: показатели 4,9e-08; годы 4,96e-10; половины 4,99e-07; бумаги 5e-09; моменты 2,45e-07 (все < 1e-6)
EVIDENCE: «показатели: чисел 696 макс 4.89e-08; годы: 336 макс 4.96e-10; половины: 144 макс 4.99e-07, дней не равны 0; бумаги: 5712 макс 5e-09; моменты: 336 макс 2.45e-07» (S/v32/sverka32_all.log)

G2 Без трёх лучших дней, условия (а), (б), (е) по стратегиям отдельно
CHECK: PYTHONPATH=. python3 S/v32/bl32.py | grep -E "макс|кандидаты|даты"
EXPECT: расхождение < 1e-6; даты 48 из 48; кандидаты S1: AC01, AC12; S2: нет
EVIDENCE: «макс |Δ sharpe| 4.58e-10, |Δ sharpe_bez| 4.99e-11, |Δ доля| 2.92e-08; даты совпали 48 из 48; кандидаты S1: [AC01, AC12]; S2: []» (S/v32/bl32.log)

G3 Списки сделок S1 AC01 и AC12 против автора (оба исполнения)
CHECK: PYTHONPATH=. python3 S/v32/trades32.py AC01 1 S1; ... AC01 0 S1; AC12 1 S1; AC12 0 S1
EXPECT: «с тикером равны: True», 79 / 79 / 58 / 58
EVIDENCE: все четыре — «мультимножества равны: True; с тикером равны: True» (79 из 79, 58 из 58)

G4 Ранг по обороту: состав и совпадение с автором по дням
CHECK: PYTHONPATH=. python3 S/v32/razbor32.py (раздел «ранг по обороту»)
EXPECT: дней допуск не совпал: 0
EVIDENCE: «дней, где допуск (17 бумаг) не совпал с автором: 0 из 1709; состав менялся 21 раз» (S/v32/razbor32.log)

G5 Разбор AC01, AC12 (годы, три дня, бумаги, шаги (д), AC11, пересечение, otn_10)
CHECK: PYTHONPATH=. python3 S/v32/razbor32.py
EXPECT: выполняется без ошибок, числа внесены в VERIFY_AC01.md / VERIFY_AC12.md / VERIFY_KRUG_25.md
EVIDENCE: S/v32/razbor32.log (код возврата 0)

G6 Честность: ≥ 200 проб на поле, 0 нарушений, контроли меняют результат
CHECK: PYTHONPATH=. python3 S/v32/chestnost32.py otn|maks|oborot|oborot_d|chas; мутанты — mutanty32.py
EXPECT: нарушений 0 по каждому полю
EVIDENCE: otn 400 / 0 (контроль 200 из 200); maks 400 / 0 (200 из 200); oborot 377 / 0 (177 из 177); oborot_d 240 / 0 (121 из 240); chas 224 / 0 (61 из 224). Мутанты: otn_ind_cl_D 55 из 100; ms_budushchee 54 из 100; oborot_s_D 1 из 240; den_tekushchij 4 из 224

G7 Хэши и вердикты совпадают с текущими
CHECK: cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr && PYTHONPATH=. python3 S/sverka_heshej.py AC01 AC12
EXPECT: VSE_OK
EVIDENCE: «kod b3cb8b4dc7d3 dannye dff1ea63b614; AC01 True True True ВЕРДИКТ: подтверждено; AC12 True True True ВЕРДИКТ: подтверждено; VSE_OK»

G8 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git status --short moex_volatility | grep -v out/
EXPECT: пусто
EVIDENCE: пусто на 07.12.2026 21:19 (изменены только файлы владения V32; неотслеживаемые файлы листа I2)
