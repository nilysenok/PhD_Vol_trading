# GATES_V35 — независимая проверка круга 27 и правок K40c (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v35/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=.

G1 Расхождение с автором ≤ 1·10⁻⁶ (12 вариантов AE, показатели, годы, половины, бумаги, моменты)
CHECK: PYTHONPATH=. python3 S/v35/sverka35.py AE01,AE02,AE03,AE04,AE05,AE06,AE07,AE08,AE09,AE10,AE11,AE12 all | grep "== "
EXPECT: все максимумы < 1e-6
EVIDENCE: «показатели: чисел 696 макс 2.65e-07; годы: 336 макс 4.94e-10; половины: 144 макс 4.98e-07, дней не равны 0; бумаги: 5712 макс 3.14e-08; моменты: 336 макс 4.96e-08» (S/v35/sverka35_all.log)

G2 Без трёх лучших дней; условия (а), (б), (е) по стратегиям отдельно
CHECK: PYTHONPATH=. python3 S/v35/bl35.py | grep -E "макс|кандидаты|даты"
EXPECT: расхождение < 1e-6; даты 48 из 48; кандидатов S2: нет
EVIDENCE: «макс |Δ sharpe| 4.58e-10, |Δ sharpe_bez| 4.45e-10, |Δ доля| 4.51e-08; даты 48 из 48; кандидаты S1: [AE01…AE08] (тождественны S1 AC01); кандидаты S2: []» (S/v35/bl35.log)

G3 S1 AE01–AE08 тождественна S1 AC01; отбор maks_pozicij одинаков при обоих исполнениях
CHECK: PYTHONPATH=. python3 S/v35/ident35.py
EXPECT: расхождение 0, списки сделок равны, множества отклонённых равны
EVIDENCE: «16 из 16: макс |Δ| 0, списки равны True; AE09–AE12 S1/S2: множества отклонённых e0 = e1 True (5, 1, 5, 21)» (S/v35/ident35.log)

G4 Причины: polosa_10m (первый бар, средняя сделка, сигналов в день), vnutri (шаги условия, шаги (д)), I06 с весом (доля ставки, нулевая ставка, отклонено пределом, условие (е) у I06)
CHECK: PYTHONPATH=. python3 S/v35/razbor35a.py; razbor35b.py; razbor35c.py
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_27.md
EVIDENCE: S/v35/razbor35a.log, razbor35b.log, razbor35c.log (код возврата 0; первый бар 92 % у AE05; vnutri 3310 → 29; доля ставки 5,8 % у I06 и 44,3 % у AC01; (е) у I06 0,295–0,352)

G5 Честность: ≥ 200 проб на поле, 0 нарушений, контроли меняют результат, мутанты ловятся
CHECK: PYTHONPATH=. NEV=100 NNE=100 python3 S/v35/chestnost35.py polosa10m; ... vnutri; NEV=60 NNE=60 python3 S/v35/chestnost35_mp.py; мутанты MUT=p10_s_D, MUT=vnutri_den_D, MUT=sila_budushchee (mp)
EXPECT: нарушений 0; контроли > 0; мутанты > 0
EVIDENCE: polosa10m 400 / 0 (контроли 199–200 из 200, своё 115 из 200), мутант 70 из 100; vnutri 278 / 0 (78 из 78, чужие 74 из 78, своё 16 из 78), мутант 52 из 100; maks_pozicij 310 / 0 (69–70 из 70), мутант 8 из 190 (S/v35/chestnost35_*.log)

G6 Д1: корреляция пары по торговому ряду, AD06/I06 и AC01/AC01 на разработке; вес не меняет
CHECK: PYTHONPATH=. python3 S/v35/para35.py | sed -n 1,16p (вывод — в файл S/v35/para35.log)
EXPECT: AD06+I06 −0,051; AC01+AC01 0,246887 = KRUG_25; разность при весе 0
EVIDENCE: −0,051029; 0,246887 (KRUG_25 0,2468865588); корреляция AD06 и AC01 с I06 равна до 12 знаков (S/v35/para35.log)

G7 Д2, Д3: формулировки PAKET_AC01.md = csv; ячейки PARA_LUCHSHAYA.md = VOROTA_*; мера и планка по К-017
CHECK: PYTHONPATH=. python3 S/v35/para35.py | grep -E "ячеек|мера|S1 меняющие|2022–03.02.2026:"
EXPECT: 2 из 6 / 1 из 6 / S2 0 из 8; 6 из 6 / 7 из 8; расхождений 0; 81,21 / 0 и 80,77 / 0
EVIDENCE: «(б) 2 из 6; (б)+(е) 1 из 6; S2 0; 2022–2026: S1 6 из 6, S2 (б) 7 из 8; ячеек 32, расхождений 0; мера 81.2087 / 80.7714, планка 0» (S/v35/para35.log)

G8 Д3: мутант «граница чтения +60 дней» (и +20) ловится тестами автора; мутанты пары (в копии S/v35/mut35/)
CHECK: cd S/v35/mut35 && PYTHONPATH=$PWD python3 -m pytest tests/test_kontr_pr_k40_c.py tests/test_kontr_pr_k40_para.py tests/test_kontr_pr_k40_vorota_para.py -q -p no:cacheprovider (по одному мутанту)
EXPECT: мутанты падают
EVIDENCE: +60 дней — 2 failed (test_schetchik_granica_chteniya, test_mutant_granica_chteniya_vpered); +20 дней — test_schetchik_granica_chteniya падает; запись просмотров после чтения — 5 failed; пересечение дат — 4 failed; S2 из варианта 1 в para_smesh_vorota — 1 failed; **S2 из варианта 1 в para_smesh.razrabotka — 50 passed (не пойман; пробел теста, названо в VERIFY_K40c.md)**; в копии K41: `vnutri` строго — 7 failed, polosa_10m нестрого — 3 failed (test_kontr_pr_k41_mutanty)

G9 Тесты автора на синтетике (без полного набора)
CHECK: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m pytest tests/test_kontr_pr_k40_c.py tests/test_kontr_pr_k40_para.py tests/test_kontr_pr_k40_vorota_para.py tests/test_kontr_pr_k41_polosa.py tests/test_kontr_pr_k41_pozicij.py tests/test_kontr_pr_k41_chestnost.py tests/test_kontr_pr_k41_mutanty.py -q -p no:cacheprovider
EXPECT: passed
EVIDENCE: 116 passed in 7.48s

G10 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git status --short moex_volatility tests | grep -v out/
EXPECT: пусто
EVIDENCE: пусто на 08.12.2026 00:04 (неотслеживаемые — kontr/out/ и файлы листа V35: VERIFY_KRUG_27.md, VERIFY_K40c.md, GATES_V35.md)

G11 Запреты: данные ≥ 2022 и out/pravila/vorota/ не читались; сценарии ворот не запускались
CHECK: grep -l -E "import .*vorota|from .*vorota|out/pravila/vorota|para_smesh_vorota\.zapusk|vorota_ustoj\.zapusk" S/v35/*.py (ручной по остальным пунктам)
EXPECT: пусто; расчёт только на разработке 27.03.2015–30.12.2021 (L.NACH … G_RAZ; дневные бары den13.pkl до 2021-12-30); открытый период — только выпущенные VOROTA_*.csv, VOROTA_STAVKA.csv
EVIDENCE: grep пусто (код возврата 1); тесты — только синтетика
