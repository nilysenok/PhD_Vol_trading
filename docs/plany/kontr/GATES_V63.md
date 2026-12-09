# GATES_V63 — независимая проверка круга 54 и кандидатов BF05, BF08, BF10 (09.12.2026, 07:53 по `date`)

V = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v63 (скрипты и логи); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr, `PYTHONPATH=. python3`. Кэш рядов V/chleny63.pkl (строится при первом запуске).

G1 Мои BF01, BF02 (выход по времени 13:00 / 14:00; оба исполнения) и сборки BF03–BF12 против KRUG_54*.csv
CHECK: PYTHONPATH=. python3 V/sverka63.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pokaz 4.73e-09 (432); bez 4.43e-09 (96); gody 4.97e-10 (336); pol 4.99e-07 (96); tik 4.57e-09 (3264); kor 3.98e-10 (236); расхождений > 1e-6: 0» (V/sverka63.log)

G2 JSON BF01–BF12, KARTOCHKA_54.json и номера попыток против карточки
CHECK: PYTHONPATH=. python3 V/json63.py | tail -1
EXPECT: несовпадений: 0
EVIDENCE: «несовпадений: 0» (V/json63.log)

G3 Базы с полной точностью, правило выбора по семействам и стратегиям
CHECK: PYTHONPATH=. python3 V/analiz63a.py | grep -E "^    ->"
EXPECT: ran S1 и S2 — BF05; ves S1 и S2 — BF08; chlen S1 и S2 — BF10
EVIDENCE: «ran S1: открывается BF05»; «ran S2: BF05»; «ves S1: BF08» (BF09 sh3 1,56776 < 1,56875 — нет); «ves S2: BF08»; «chlen S1: BF10»; «chlen S2: BF10» (BF11 / S2 проходит, sh3 ниже) (V/analiz63a.log)

G4 Разбор: закрыто по времени при 13:00 / 14:00 / 15:00, результат с и без, бар выхода, честность, просадка по бумагам
CHECK: PYTHONPATH=. python3 V/analiz63b.py | grep -c "те же побайтно: True; после порчи баров 10:00-1[34]:00 те же: False"
EXPECT: 8
EVIDENCE: 8; закрыто по времени S1 20 / 19 / 19, S2 17 / 16 / 16 (следующий бар); бар выхода — минуты 780 и 840 (одна сделка у каждой стратегии — 830, бара 14:00 нет) (V/analiz63b.log)

G5 Соседи по времени (11:00–16:00), шаги (д), бутстрап, без трёх бумаг, половины, разложение веса и выхода
CHECK: PYTHONPATH=. python3 V/analiz63c.py | grep -E "^BF05 S1: Δ Шарпа"
EXPECT: код возврата 0; бутстрап и разложение напечатаны
EVIDENCE: BF05 S1: Δ отношения +0,0431, доля ≤ 0 0,020; BF05 S2 0,124; BF08 0,511 / 0,188; BF10 0,613 / 0,304; без трёх бумаг, половины, годы, разложение напечатаны (V/analiz63c.log)

G6 Мутанты моего кода ловятся сверкой
CHECK: PYTHONPATH=. python3 V/mut63.py | grep "мутант" | grep "НЕ ЛОВИТСЯ" | grep -vc "цель в баре выхода не проверяется"
EXPECT: 0 (верный код |Δ| < 1e-6; каждый мутант, кроме «цель в баре выхода» у BF01, |Δ| ≥ 1e-4)
EVIDENCE: 0; верный ≤ 4,6·10⁻¹⁰; не ловятся 2 (BF01 S1 и S2, Δ 2,7·10⁻¹⁰ и 6,2·10⁻¹¹ — нет сделки, достигшей цели в баре 13:00); 54 мутанта ловятся (V/mut63.log)

G7 Хэши BF05, BF08, BF10 (sha_koda, sha_dannyh, sha_varianta_json)
CHECK: PYTHONPATH=. python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v53/hash53.py BF05 BF08 BF10
EXPECT: три хэша равны строкам VERIFY_BF05.md, VERIFY_BF08.md, VERIFY_BF10.md
EVIDENCE: sha_koda 3abada36…2726, sha_dannyh dff1ea63…3665; sha_varianta_json BF05 409f09c3…bbf5, BF08 fec5bdce…256e, BF10 89536ef1…896f (равны строкам файлов)

G8 Сверка хэшей инструментом
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py BF05 BF08 BF10
EXPECT: VSE_OK
EVIDENCE: «BF05 True True True ВЕРДИКТ: подтверждено»; «BF08 True True True …»; «BF10 True True True …»; «VSE_OK»

G9 Последние строки VERIFY_BF05 / BF08 / BF10 — ровно «ВЕРДИКТ: …»; первая строка VERIFY_KRUG_54.md — вердикт
CHECK: tail -qn1 docs/plany/kontr/pravila/VERIFY_BF05.md docs/plany/kontr/pravila/VERIFY_BF08.md docs/plany/kontr/pravila/VERIFY_BF10.md; head -1 docs/plany/kontr/pravila/VERIFY_KRUG_54.md | cut -c1-30
EXPECT: три строки «ВЕРДИКТ: подтверждено»; «ВЕРДИКТ: подтверждено — круг 5»
EVIDENCE: три строки «ВЕРДИКТ: подтверждено»; «ВЕРДИКТ: подтверждено — круг 5»

G10 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1 | cut -c1-9
EXPECT: пусто; HEAD 2d3c294d1
EVIDENCE: пусто; 2d3c294d1

Реестр: закрыто 10 из 10. Отступления: (1) индексные члены AY06 и J22, а также AR01 и BE03 (кэши прежних кругов; BE03 совпал с V62) взяты из моих кэшей; (2) таблица моментов и `bezdiv*` не сверялись; (3) условие (д): время ±1 час (13:00, 15:00; дополнительно 11:00, 12:00, 16:00), вес разрыва 1,09 / 1,15, вес члена 1,2 / 1,6; (4) полный набор тестов не запускался; (5) мера на 2022–03.02.2026 не проверялась (данные ≥ 2022 не читались); (6) «без трёх лучших бумаг» — вклад бумаг обнулён, делитель 17 сохранён; (7) мутант «цель в баре выхода» у BF01 не ловится (эквивалентен на этих данных).

ВЕРДИКТ: подтверждено — круг 54: BF05, BF08, BF10 открываются по правилу карточки по обеим стратегиям; расчёт воспроизведён моим кодом (≤ 5·10⁻⁷); прирост значим только у BF05 / S1 (отношение, доля ≤ 0 0,020); у BF10 / S1 без трёх лучших бумаг и во второй половине хуже BE07
