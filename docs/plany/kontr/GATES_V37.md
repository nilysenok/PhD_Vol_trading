# GATES_V37 — независимая проверка круга 29, AG11/AG12 и листа K43 (08.12.2026)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v37/); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr с PYTHONPATH=.

G1 Сверка 12 вариантов AG с автором ≤ 1·10⁻⁶
CHECK: PYTHONPATH=. python3 S/v37/sverka37.py (лог S/v37/sverka37_all.log)
EXPECT: все максимумы < 1e-6
EVIDENCE: 696 показателей макс 5e-9; годы 4.9e-10; бумаги 4.6e-9; моменты и половины ≤ 5e-7; «без трёх» 48/48, даты 48/48

G2 Условия (а), (б), (е) по стратегиям; кандидаты
CHECK: PYTHONPATH=. python3 S/v37/bl37.py
EXPECT: кандидаты S2: AG11, AG12
EVIDENCE: AG11 S2 0.8875 / 0.6627 / 83; AG12 S2 0.9395 / 0.7114 / 83; AG04 S2 (е) 0.499019; AG04 S1 0.7744 / 0.5422 / 76 ниже базы

G3 Списки сделок против автора
CHECK: bash S/v37/trades_run.sh (S/v37/trades37.log)
EXPECT: равны
EVIDENCE: 19 из 19 комбинаций равны

G4 AG11/AG12 S2: списки = AF05, шесть показателей, Шарп при трёх ставках, сумма долей, просадка портфеля
CHECK: PYTHONPATH=. python3 S/v37/razbor37a.py (razbor37a.log)
EXPECT: код возврата 0; числа в VERIFY_AG11/AG12
EVIDENCE: 0; 97 = 97 = 97 сделок, ×1.6/×2.0 ровно; Шарп 0.7325/0.8875/0.9395, нулевая ставка 1.082457, на занятую 1.059178; сумма долей ≤ 0.3529; просадка 0.386/0.617/0.771 %

G5 Причины: ρ, единицы, половины; «вчера»
CHECK: PYTHONPATH=. python3 S/v37/razbor37b.py; razbor37c.py; stat37.py
EXPECT: код возврата 0; числа в VERIFY_KRUG_29
EVIDENCE: 0; ρ ≤ 1.5: 3.8/4.8 % (автор 1.7 % не воспроизведено); смена 14–245× у 15 из 17; половины t 1.13 / 0.32; «вчера» разности не выше шума

G6 Честность: ≥ 200 проб на поле, контроли, мутанты
CHECK: NEV=45 NNE=45 python3 S/v37/chestnost37.py {obem,vchera,sigma}; MUT=… (mut_run.sh, mut_run2.sh)
EXPECT: нарушений 0; контроли срабатывают; мутанты ловятся
EVIDENCE: obem 360/0, vchera 720/0, sigma 720/0; контроли C_* 100 %; мутанты: obem_s_D, vchera_den_D, sigma_s_vchera, obem_cel_ne_proverena ловятся; obem_vhod_open — только S_vhod0 (3/60)

G7 K43: устойчивость AF05 своим расчётом
CHECK: PYTHONPATH=. python3 S/v37/ustoj37.py
EXPECT: расхождение < 1e-6
EVIDENCE: макс 4.6e-10; флаги 24/24; «без бумаги» 72 строки 5e-10; бутстрап совпал

G8 K43: код и тесты, свой мутант
CHECK: PYTHONPATH=. python3 -m pytest tests/test_kontr_pr_k43_*.py -q; мутанты в S/v37/mut
EXPECT: 24 passed; мутанты ловятся
EVIDENCE: 24 passed; 2 мутанта из 3 ловятся, 3-й (убрано «сделок ≥ 50» в своде) не ловится

G9 PARA_LUCHSHAYA: ячейки, мера К-017, подписи
CHECK: PYTHONPATH=. python3 S/v37/para37.py
EXPECT: ячейки равны, мера 58.1 %, планка 2
EVIDENCE: 24 ячейки 4.75e-9; 58.139345 %, планка 2; 8 соседних пар равны

G10 Хэши VERIFY_AG11/AG12 совпадают, вердикт последней строкой
CHECK: PYTHONPATH=. python3 S/sverka_heshej.py AG11 AG12
EXPECT: VSE_OK
EVIDENCE: «kod 9836a011c310 dannye dff1ea63b614; AG11 True True True ВЕРДИКТ: подтверждено; AG12 True True True …; VSE_OK»

G11 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git status --short moex_volatility tests | grep -v out/
EXPECT: пусто
EVIDENCE: пусто (неотслеживаемые — kontr/out/ и файлы листа V37)

G12 Запреты: данные ≥ 2022 и out/pravila/vorota/ не читались
CHECK: grep -l -E "import .*vorota|out/pravila/vorota|para_smesh_vorota\.zapusk|vorota_ustoj\.zapusk" S/v37/*.py
EXPECT: пусто
EVIDENCE: grep пусто (код возврата 1)

Реестр: закрыто 12 из 12.
