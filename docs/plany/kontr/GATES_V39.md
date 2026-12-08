# GATES_V39 — независимая проверка круга 31 и кандидатов AI01, AI02 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v39/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=.

G1 Расхождение с автором ≤ 1·10⁻⁶ (12 вариантов AI, показатели, годы, половины, бумаги, моменты)
CHECK: PYTHONPATH=. python3 S/v39/sverka39.py AI01,AI02,AI03,AI04,AI05,AI06,AI07,AI08,AI09,AI10,AI11,AI12 all | grep "== "
EXPECT: все максимумы < 1e-6
EVIDENCE: «показатели: чисел 696 макс 5e-09; годы: 336 макс 4.89e-10; половины: 144 макс 5e-07, дней не равны 0; бумаги: 5712 макс 4.62e-09; моменты: 336 макс 4.99e-08» (S/v39/sverka39_all.log)

G2 Без трёх лучших дней; условия (а), (б), (е) по стратегиям отдельно, следующий бар
CHECK: PYTHONPATH=. python3 S/v39/bl39.py | grep -E "совпало|макс|даты|кандидаты"
EXPECT: расхождение < 1e-6; даты 48 из 48; кандидаты S1: AI01, AI02 (и AI11 ниже базы); S2: AI01, AI02
EVIDENCE: «совпало строк 48 из 48; макс |Δ sharpe| 3.18e-10, |Δ sharpe_bez| 4.56e-10, |Δ доля| 2.45e-08; даты 48 из 48; кандидаты S1: [AI01, AI02, AI11]; кандидаты S2: [AI01, AI02]» (S/v39/bl39.log); AI11 S1 0,5512 ниже базы 0,5805 — не открывается, AI11 S2 без трёх 0,497378 — (е) нет; нового кандидата, не названного автором, нет

G3 Списки сделок против кода автора (бумага, вход, выход, сторона)
CHECK: sh S/v39/trades_run.sh (S/v39/trades39.log)
EXPECT: «с тикером равны: True» во всех 23 сверках
EVIDENCE: 23 из 23 True (AI01 S1 93 / S2 83; AI02 S1 e=0,1 93 / S2 83; AI03 S1 e=0,1 60 / S2 51; AI04 S1 46; AI05 S1 51 / S2 43; AI06 S2 e=0 50 / S1 59; AI07 S1 47 / S2 38; AI08 S1 46 / S2 45; AI09 S1 75; AI10 S2 16; AI11 S1 84 / S2 74; AI12 S1 68 / S2 60)

G4 AI01 / AI02: тождество списков сделок AH09 / AG11, вес ×1,7 и ×2,0, Шарп по определению / при нулевой ставке / на занятую часть, доли капитала, шесть показателей, годы, лучшие дни (3 / 4 / 5 / 10), бумаги, бутстрап, шаги (д)
CHECK: PYTHONPATH=. python3 S/v39/razbor39a.py (S/v39/razbor39a.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AI01.md, VERIFY_AI02.md
EVIDENCE: код возврата 0; списки S1 равны AH09 (93 из 93), результат сделки ровно ×1,7 / ×2,0 (макс отклонение 0); S2 равна AG11 (разность рядов 0); Шарп (а) 0,7820 / 0,9368 / 0,9683, (б) 1,0919 у всех, (в) 1,0687 у всех; наибольшая сумма долей 0,200 / 0,235 (след. бар), 0,300 / 0,353 (закрытие t), одновременно ≤ 3 позиций; без пяти лучших дней 0,5715 / 0,5985 (S1), 0,5256 (S2); шаги (д): S1 AI01 9 / 7 / 7, AI02 9 / 8 / 7; S2 9 / 7 / 7 из 10

G5 Причины: сторона сделки, лимитный вход, календарь
CHECK: PYTHONPATH=. python3 S/v39/razbor39b.py (S/v39/razbor39b.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_31.md
EVIDENCE: код возврата 0; короткие AH09 S1 46 сделок +0,823 % после комиссии, длинные 47: +0,206 %, p перестановок 0,059; доля коротких в результате AC01 64,3 %, AH09 79,6 %, AF05 87,6 %; неисполненные лимитные сигналы дают +0,84…+1,01 % (S1), исполнено 45–65 %; перерыв: разность −0,08 п.п., p 0,85; отсечка: −0,31, p 0,57

G6 Честность: ≥ 200 проб на поле, 0 нарушений, контроли срабатывают, мутанты ловятся
CHECK: sh S/v39/ch_run.sh (NEV=100 NNE=20; мутанты NEV=20 NNE=5); python3 S/v39/mut_itog.py (S/v39/mut_itog.log)
EXPECT: нарушений 0; контроли C_* = все; точные проверки S_* / P_* / E_* = 0 нарушений; мутанты пойманы
EVIDENCE: limit Z 9760 / 0, S 853 / 0, C 665 / 665; kalendar Z 3486 / 0, S/E 9744 / 0, C 402 / 402; storona Z 3655 / 0, S 428 / 0, C 155 / 155; мутанты 8 из 8 пойманы (limit_okno_s_pervogo, limit_srok_plus1, limit_vsegda_po_L, limit_zaglyad, pereryv_2, pereryv_budushchee, otsechka_sdvig, nap_posle_scheta)

G7 Хэши VERIFY_AI01 / AI02 совпадают с текущими, последняя строка — вердикт
CHECK: PYTHONPATH=. python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/sverka_heshej.py AI01 AI02
EXPECT: VSE_OK
EVIDENCE: «kod bb76439dcd41 dannye dff1ea63b614; AI01 True True True ВЕРДИКТ: подтверждено; AI02 True True True ВЕРДИКТ: подтверждено; VSE_OK»

G8 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git status --short moex_volatility tests | grep -v out/
EXPECT: пусто
EVIDENCE: пусто на 08.12.2026 (неотслеживаемые — kontr/out/ и файлы листа V39: VERIFY_KRUG_31.md, VERIFY_AI01.md, VERIFY_AI02.md, GATES_V39.md)

G9 Запреты: данные ≥ 2022 и out/pravila/vorota/ не читались; сценарии ворот не запускались
CHECK: grep -l -E "import .*vorota|from .*vorota|out/pravila/vorota|para_smesh_vorota\.zapusk|vorota_ustoj\.zapusk" S/v39/*.py
EXPECT: пусто; расчёт только на разработке 27.03.2015–30.12.2021 (загрузка dannye_tf.zagruzit("10m", "razrabotka"))
EVIDENCE: grep пусто (код возврата 1)
