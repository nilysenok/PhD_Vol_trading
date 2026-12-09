# GATES_V66 — независимая проверка круга 57 и кандидатов BI03, BI07 по S2 (09.12.2026, 09:15 по `date`)

V = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v66 (скрипты и логи); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr, `PYTHONPATH=. python3`.

G1 Мои члены BI01, BI02 (свой `ves.posle`) и сборки BI03–BI10 против KRUG_57*.csv (оба столбца исполнения)
CHECK: PYTHONPATH=. python3 V/sverka66.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pokaz 4.73e-09 (360); bez 4.51e-09 (80); gody 4.96e-10 (280); pol 5e-07 (80); tik 4.8e-09 (2720); kor 4.63e-10 (184); расхождений > 1e-6: 0» (V/sverka66.log)

G2 Контроль моего `ves.posle`: k = 2 воспроизводит кэш BF02
CHECK: PYTHONPATH=. python3 V/sverka66.py | grep "контроль posle"
EXPECT: |d| = 0 у четырёх строк, число сделок равно
EVIDENCE: «|d| 0.00e+00» (S1, S2; e = 0, 1); сделок 68/68, 60/60, 63/63, 55/55

G3 JSON BI01–BI10, KARTOCHKA_57.json, BI01 / BI02 против BF02, попытки 1533–1552
CHECK: PYTHONPATH=. python3 V/json66.py | tail -1
EXPECT: несовпадений: 0
EVIDENCE: «несовпадений: 0»

G4 Пороги (BG11 / S2), правило выбора по семействам
CHECK: PYTHONPATH=. python3 V/analiz66a.py | grep -E "^    ->"
EXPECT: BI03; BI07; никто
EVIDENCE: «sborka_tochka: BI03», «sborka_ans_1415: BI07», «sborka_posle: никто» (V/analiz66a.log)

G5 Шаги (д): вес разрыва, доля времён
CHECK: PYTHONPATH=. python3 V/analiz66a.py | sed -n '/== 3/,/== 4/p'; PYTHONPATH=. python3 V/analiz66d.py
EXPECT: напечатаны соседи обоих кандидатов
EVIDENCE: BI03 проходит при весе 1,18–1,28, не проходит при AY06 1,6 (отношение 0,4119 < 0,4148); BI07: доля ±0,1 проходит, вес разрыва 1,18 не проходит (sh3 1,5474 < 1,5493)

G6 Бутстрап, без трёх лучших бумаг, половины
CHECK: PYTHONPATH=. python3 V/analiz66c.py | grep -E "над"
EXPECT: код возврата 0; пять строк
EVIDENCE: доли ≤ 0 (Шарп / отношение): BI03 над BG03 0,492 / 0,686, над BG11 0,095 / 0,057; BI07 над BG03 0,567 / 0,761, над BG11 0,360 / 0,367, над BI03 0,948 / 0,949 (V/analiz66c.log)

G7 Мутанты моего кода ловятся сверкой
CHECK: PYTHONPATH=. python3 V/mut66.py | grep -c "НЕ ЛОВИТСЯ$"
EXPECT: 0 (верный < 1e-6, каждый мутант |Δ| ≥ 1e-4)
EVIDENCE: «НЕ ЛОВИТСЯ всего: 0»; ловятся 42; верный ≤ 4,6·10⁻¹⁰ (V/mut66.log)

G8 Хэши BI03, BI07
CHECK: PYTHONPATH=. python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v53/hash53.py BI03 BI07
EXPECT: хэши равны строкам VERIFY_BI03 / BI07.md
EVIDENCE: sha_koda 3abada36…2726, sha_dannyh dff1ea63…3665; sha_varianta_json BI03 11416aaf…c104a, BI07 2afc6a20…58c0 (равны строкам файлов)

G9 Сверка хэшей инструментом
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py BI03 BI07
EXPECT: VSE_OK
EVIDENCE: «BI03 True True True ВЕРДИКТ: подтверждено», «BI07 True True True ВЕРДИКТ: подтверждено», «VSE_OK»

G10 Последние строки VERIFY_BI* — ровно «ВЕРДИКТ: …»; первая строка VERIFY_KRUG_57.md — вердикт
CHECK: tail -qn1 docs/plany/kontr/pravila/VERIFY_BI03.md docs/plany/kontr/pravila/VERIFY_BI07.md; head -1 docs/plany/kontr/pravila/VERIFY_KRUG_57.md | cut -c1-30
EXPECT: две строки «ВЕРДИКТ: подтверждено»; «ВЕРДИКТ: подтверждено — круг 5»
EVIDENCE: совпало

G11 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1 | cut -c1-9
EXPECT: пусто; HEAD 8a3d33bcb
EVIDENCE: пусто; 8a3d33bcb

Реестр: закрыто 11 из 11.
Отступления: (1) BF02, BE03, AY06 — из моих кэшей прежних кругов (BI01, BI02 считаны заново, контроль G2); (2) таблицы моментов и `bezdiv*` не сверялись; (3) условие (д) прочитано как «у соседа проходит то же правило выбора»; доля времён ±0,1 — доля 14:00 в сумме 1,23; (4) полный набор тестов не запускался; (5) мера на 2022–03.02.2026 не проверялась; (6) «без трёх лучших бумаг» — вклад обнулён, делитель 17.

ВЕРДИКТ: подтверждено — BI03 и BI07 по правилу карточки; у BI07 (д) нарушено по весу разрыва −0,05 (на 0,0020 по sh3); приросты над базами не значимы
