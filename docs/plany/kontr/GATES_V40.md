# GATES_V40 — независимая проверка круга 32 и кандидатов AJ01, AJ02, AJ03, AJ08 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v40/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=.

G1 Расхождение с автором ≤ 1·10⁻⁶ (12 вариантов AJ, показатели, годы, половины, бумаги, моменты)
CHECK: PYTHONPATH=. python3 S/v40/sverka40.py AJ01,AJ02,AJ03,AJ04,AJ05,AJ06,AJ07,AJ08,AJ09,AJ10,AJ11,AJ12 all | grep "== "
EXPECT: все максимумы < 1e-6
EVIDENCE: «показатели: чисел 696 макс 4.66e-08; годы: 336 макс 4.87e-10; половины: 144 макс 5e-07, дней не равны 0; бумаги: 5712 макс 5e-09; моменты: 336 макс 4.77e-08» (S/v40/sverka40_all.log)

G2 Без трёх лучших дней; условия (а), (б), (е) по стратегиям отдельно, следующий бар
CHECK: PYTHONPATH=. python3 S/v40/bl40.py | grep -E "совпало|макс|даты|кандидаты"
EXPECT: расхождение < 1e-6; даты 48 из 48; кандидаты S1: AJ01, AJ02, AJ03, AJ08; S2: те же (и AJ09–AJ12 = AF05, не новые)
EVIDENCE: «совпало строк 48 из 48; макс |Δ sharpe| 4.97e-10, |Δ sharpe_bez| 4.56e-10, |Δ доля| 2.29e-08; даты 48 из 48; кандидаты S1: [AJ01, AJ02, AJ03, AJ08]; кандидаты S2: [AJ01, AJ02, AJ03, AJ08, AJ09, AJ10, AJ11, AJ12]» (S/v40/bl40.log); S2 AJ09–AJ12 побайтно = AF05 (0,7325 / 0,5288), прироста над базой нет; AJ07 (е) 0,4584 / 0,4877 — нет; нового кандидата, не названного автором, нет

G3 Списки сделок против кода автора (бумага, вход, выход, сторона)
CHECK: sh S/v40/trades_run.sh (S/v40/trades_a.log, trades_b.log, trades_c.log)
EXPECT: «с тикером равны: True» во всех 29 сверках
EVIDENCE: 29 из 29 True (AJ01 S1 93 / S2 83 оба исполнения; AJ02 93 / 83; AJ03 S1 68 оба, S2 63; AJ04 136 / 121; AJ05 161 / 141; AJ06 80 / 77; AJ07 87 / 79; AJ08 S1 79 оба, S2 75; AJ09 99 / 83; AJ10 786; AJ11 52; AJ12 70; AI02 S1 93, S2 83; AI01 S1 93)

G4 Тождество AJ01 = AI02, AJ02 = AI01 (таблицы сделок и дневные ряды)
CHECK: PYTHONPATH=. python3 S/v40/razbor40a.py | grep -A9 "0. ТОЖДЕСТВО" (S/v40/razbor40a.log)
EXPECT: «список равен: True», «побайтно равны: True», макс разность рядов 0 во всех 8 строках
EVIDENCE: 8 из 8 True, макс разность 0; Шарп AJ01 S1 0,968289 (e=1), AJ02 S1 0,936804, S2 0,887452

G5 JSON вариантов AJ01–AJ12 против таблиц карточки
CHECK: python3 -I S/v40/checkjson40.py | tail -1
EXPECT: расхождений: 0
EVIDENCE: «расхождений: 0» (12 из 12)

G6 AJ03, AJ08: длинные, плато / пик, перестановки, хрупкость, шаги (д), бутстрап
CHECK: PYTHONPATH=. python3 S/v40/razbor40a.py; PYTHONPATH=. python3 S/v40/razbor40d.py (S/v40/razbor40a.log, razbor40d.log)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_AJ03.md, VERIFY_AJ08.md
EVIDENCE: код возврата 0; AJ03 длинных 22 / 18 (остались 18 из 47, убраны 29, p 0,213 / 0,824); AJ08 33 / 30 (убраны 14, p 0,526 / 0,238); без пяти дней AJ03 0,644 / 0,486, AJ08 0,509 / 0,499; без трёх лучших бумаг 0,426 / 0,304 и 0,306 / 0,296; вход на бар позже AJ03 0,130 / 0,102, AJ08 0,310 / 0,098 (база 0,248 / −0,006); шаги (д) AJ03 S1 8 / 7 / 5, S2 7 / 5 / 4; AJ08 6 / 4 / 4 у обеих

G7 Причины: короткие при пороге 1,5; пробой диапазона
CHECK: PYTHONPATH=. python3 S/v40/razbor40c.py; PYTHONPATH=. python3 S/v40/razbor40b.py (S/v40/razbor40c.log, razbor40b.log, раздел 3)
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_32.md
EVIDENCE: код возврата 0; короткие силы < 2,0: −0,584 % (71) против +0,803 % (43), p 0,0008 (S1); пробой AJ09: продолжение дня +0,13 % против −1,01 % у базы, сделки вне базовых сигналов −0,744 % (69) против +0,810 % (30), p 0,013. Раздел 2 скрипта razbor40b (сила по моей формуле z / полосы) заменён razbor40c (сила по порогам сетки моего движка): первая версия давала несогласованные интервалы и в отчёт не вошла

G8 `zapret_korotkih` на синтетике 2022; `maks_signalov` считает до отбора
CHECK: PYTHONPATH=. python3 S/v40/chestnost40.py zapret | tail -25 (S/v40/chestnost40_zapret.log)
EXPECT: короткие 24.02–31.05 не открываются, 23.02 и 01.06 открываются; длинные не затронуты; нарушений 0
EVIDENCE: 23.02, 01.06, 14.06 открываются; 24.02, 25.02, 15.03, 30.05, 31.05 — нет; длинные 24.02, 15.03, 31.05, 01.06 — да; 15.03 cnt 6 (сделок 0), 12.04 cnt 4 (длинная есть); Z 298 / 0, контроли 288 / 288; мутанты конец, начало, до `maks_signalov` пойманы

G9 Честность: ≥ 200 проб на поле, 0 нарушений, контроли срабатывают, мутанты ловятся
CHECK: sh S/v40/ch_run.sh (NEV=60 NNE=15; мутанты NEV=15 NNE=4); python3 S/v40/mut_itog40.py (S/v40/mut_itog40.log)
EXPECT: нарушений 0; контроли C_* = все; E_* / S_* = 0 нарушений; мутанты пойманы
EVIDENCE: storony Z 3825 / 0, S / E 4181 / 0, C 6 / 6; filtr Z 3825 / 0, S / E 4062 / 0, C 482 / 483 (порча ×100 не опустила одну маску); diapazon Z 5049 / 0, S / E 5449 / 0, C 474 / 474; zapret 586 / 0; мутанты 9 из 10 пойманы (diapazon_s_D, okno_minus1, nestrogo, filtr_rynok_D, filtr_trend_D, storony_naoborot, zapret ×3); не пойман diapazon_strogo_porog — эквивалентный (равенство |g| = porog·σ не встречается); Z-пробой не ловит diapazon_s_D (0 из 680), ловит точная проверка E
NOTE: storony_naoborot и ch_run.sh запускались дважды (первый прогон storony — с неверным независимым расчётом полосы, ошибка моя; исправлен по KARTOCHKA_28: полоса по дневным простым доходностям; прогон повторён, в отчёт идёт повторный)

G10 Хэши VERIFY_AJ01 / AJ02 / AJ03 / AJ08 совпадают с текущими, последняя строка — вердикт
CHECK: PYTHONPATH=. python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/sverka_heshej.py AJ01 AJ02 AJ03 AJ08
EXPECT: VSE_OK
EVIDENCE: «kod 29cdece86b89 dannye dff1ea63b614; AJ01 True True True ВЕРДИКТ: подтверждено; AJ02 True True True ВЕРДИКТ: подтверждено; AJ03 True True True ВЕРДИКТ: подтверждено; AJ08 True True True ВЕРДИКТ: подтверждено; VSE_OK»

G11 Код и тесты не менялись, коммитов нет
CHECK: git status --short; git log -1 --format=%h
EXPECT: только неотслеживаемые out/ (и файлы VERIFY_*, GATES_V40.md этого задания); коммит прежний 80c72fb4f
EVIDENCE: «?? docs/plany/kontr/GATES_V40.md; ?? docs/plany/kontr/pravila/VERIFY_AJ01.md, VERIFY_AJ02.md, VERIFY_AJ03.md, VERIFY_AJ08.md, VERIFY_KRUG_32.md; ?? moex_volatility/kontr/out/; коммит 80c72fb4f»; код и тесты не менялись
