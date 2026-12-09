# GATES_V65 — независимая проверка круга 56 и кандидатов BH03, BH06 по S2 (09.12.2026, 08:43 по `date`)

V = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v65 (скрипты и логи); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr, `PYTHONPATH=. python3`.

G1 Мои сборки BH01–BH12 (с моим AZ01) против KRUG_56*.csv (оба столбца исполнения)
CHECK: PYTHONPATH=. python3 V/sverka65.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pokaz 4.69e-09 (432); bez 4.95e-09 (96); gody 4.97e-10 (336); pol 4.99e-07 (96); tik 4.78e-09 (3264); kor 3.98e-10 (264); расхождений > 1e-6: 0» (V/sverka65.log)

G2 JSON BH01–BH12, KARTOCHKA_56.json, порог AZ01, попытки 1509–1532
CHECK: PYTHONPATH=. python3 V/json65.py | tail -1
EXPECT: несовпадений: 0
EVIDENCE: «несовпадений: 0»

G3 Пороги (BG11 / S2), правило выбора по семействам
CHECK: PYTHONPATH=. python3 V/analiz65a.py | grep -E "^    ->"
EXPECT: BH03; BH06; никто; никто
EVIDENCE: «sborka_chlen_ves: BH03», «sborka_promezh: BH06», «sborka_az01: никто», «sborka_chlen_bolshe: никто» (V/analiz65a.log)

G4 Шаги (д): вес разрыва ±0,05, вес члена ±0,2
CHECK: PYTHONPATH=. python3 V/analiz65a.py | sed -n '/== 3/,/== 4/p'
EXPECT: напечатаны соседи обоих кандидатов
EVIDENCE: BH06 проходит у всех; BH03 не проходит при весе AY06 1,6 (отношение 0,4141 < 0,4148)

G5 Бутстрап, без трёх лучших бумаг, половины
CHECK: PYTHONPATH=. python3 V/analiz65c.py | grep -E "^BH0[36] над"
EXPECT: код возврата 0; четыре строки
EVIDENCE: доли ≤ 0 (Шарп / отношение): BH03 над BG03 0,478 / 0,675, над BG11 0,099 / 0,057; BH06 над BG03 0,329 / 0,477, над BG11 0,283 / 0,133 (V/analiz65c.log)

G6 Мутанты моего кода ловятся сверкой
CHECK: PYTHONPATH=. python3 V/mut65.py | grep -c "НЕ ЛОВИТСЯ$"
EXPECT: 0 (верный < 1e-6, каждый мутант |Δ| ≥ 1e-4)
EVIDENCE: «НЕ ЛОВИТСЯ всего: 0»; ловятся 34; верный ≤ 3,6·10⁻¹⁰ (V/mut65.log)

G7 Контроль моего AZ01-кода: порог 2,5 и 2,0 воспроизводят AY06 и J22
CHECK: PYTHONPATH=. python3 V/sverka65.py | grep "контроль clen_ind"
EXPECT: |d| < 1e-9 у четырёх строк
EVIDENCE: «|d| 0.00e+00» (AY06, J22; S1, S2)

G8 Хэши BH03, BH06
CHECK: PYTHONPATH=. python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v53/hash53.py BH03 BH06
EXPECT: хэши равны строкам VERIFY_BH03 / BH06.md
EVIDENCE: sha_koda 3abada36…2726, sha_dannyh dff1ea63…3665; sha_varianta_json BH03 416326c5…9855, BH06 47a25df5…ebc2 (равны строкам файлов)

G9 Сверка хэшей инструментом
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py BH03 BH06
EXPECT: VSE_OK
EVIDENCE: «BH03 True True True ВЕРДИКТ: подтверждено», «BH06 True True True ВЕРДИКТ: подтверждено», «VSE_OK»

G10 Последние строки VERIFY_BH* — ровно «ВЕРДИКТ: …»; первая строка VERIFY_KRUG_56.md — вердикт
CHECK: tail -qn1 docs/plany/kontr/pravila/VERIFY_BH03.md docs/plany/kontr/pravila/VERIFY_BH06.md; head -1 docs/plany/kontr/pravila/VERIFY_KRUG_56.md | cut -c1-30
EXPECT: две строки «ВЕРДИКТ: подтверждено»; «ВЕРДИКТ: подтверждено — круг 5»
EVIDENCE: совпало

G11 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1 | cut -c1-9
EXPECT: пусто; HEAD b6bfeb201
EVIDENCE: пусто; b6bfeb201

Реестр: закрыто 11 из 11. Отступления: (1) BF02, J22, AY06 — из моих кэшей прежних кругов (AZ01 считан заново, контроль G7); (2) таблицы моментов и `bezdiv*` не сверялись; (3) условие (д) прочитано как «у соседа проходит то же правило выбора»; (4) полный набор тестов не запускался; (5) мера на 2022–03.02.2026 не проверялась; (6) «без трёх лучших бумаг» — вклад обнулён, делитель 17.

ВЕРДИКТ: подтверждено — BH03 и BH06 по правилу карточки; у BH03 (д) нарушено по весу AY06 +0,2 на 0,0008; приросты над базами не значимы
