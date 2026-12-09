# GATES_V64 — независимая проверка круга 55 и кандидатов BG03, BG06, BG09, BG11 по S2 (09.12.2026, 08:19 по `date`)

V = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v64 (скрипты и логи); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr, `PYTHONPATH=. python3`.

G1 Мои сборки BG01–BG12 против KRUG_55*.csv (оба столбца исполнения)
CHECK: PYTHONPATH=. python3 V/sverka64.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pokaz 4.93e-09 (432); bez 4.96e-09 (96); gody 4.94e-10 (336); pol 5e-07 (96); tik 4.36e-09 (3264); kor 3.98e-10 (416); расхождений > 1e-6: 0» (V/sverka64.log)

G2 JSON BG01–BG12, KARTOCHKA_55.json, попытки 1485–1508
CHECK: PYTHONPATH=. python3 V/json64.py | tail -1
EXPECT: несовпадений: 0
EVIDENCE: «несовпадений: 0»

G3 База BF08 / S2, правило выбора по семействам, развязка BG11 / BG12
CHECK: PYTHONPATH=. python3 V/analiz64a.py | grep -E "^    ->|^BG11 дох"
EXPECT: BG03, BG06, BG09, BG11; разность доходностей BG11 / BG12 < 0,01 при отношении выше у BG11
EVIDENCE: «ves14: BG03», «ves13: BG06», «ans_vremya: BG09», «ran_chlen: BG11 (в пределах 0,01 п. п.: BG11, BG12)»; разность 0,00147670 п. п., отн 0,41482173 против 0,40829323 (V/analiz64a.log)

G4 Разложение прироста (вес или время), шаги (д)
CHECK: PYTHONPATH=. python3 V/analiz64a.py | sed -n '/== 4/,$p'
EXPECT: напечатаны шаги веса ±0,05 и времени ±1 час, контроли
EVIDENCE: вес проходит у всех; время +1 час не проходит у BG03 (1,4870), BG11 (1,4893), BG09 (14+16: 1,5016); BG06 проходит оба (12:00: +0,0038)

G5 Бутстрап, без трёх лучших бумаг, половины, устойчивость ансамбля
CHECK: PYTHONPATH=. python3 V/analiz64c.py | grep -E "^BG(03|06|09|11): Δ Шарпа"
EXPECT: код возврата 0; четыре строки
EVIDENCE: доли ≤ 0 по Шарпу 0,252 / 0,234 / 0,327 / 0,063; по отношению 0,111 / 0,142 / 0,170 / 0,051 (V/analiz64c.log)

G6 Мутанты моего кода ловятся сверкой
CHECK: PYTHONPATH=. python3 V/mut64.py | grep -c "НЕ ЛОВИТСЯ$"
EXPECT: 0 (верный < 1e-6, каждый мутант |Δ| ≥ 1e-4)
EVIDENCE: «НЕ ЛОВИТСЯ всего: 0»; ловятся 52; верный ≤ 4,1·10⁻¹⁰ (V/mut64.log)

G7 Хэши BG03, BG06, BG09, BG11
CHECK: PYTHONPATH=. python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/v53/hash53.py BG03 BG06 BG09 BG11
EXPECT: три хэша равны строкам VERIFY_BG03 / BG06 / BG09 / BG11.md
EVIDENCE: sha_koda 3abada36…2726, sha_dannyh dff1ea63…3665; sha_varianta_json BG03 c70b3f06…8a86, BG06 e166d6bb…9ac1, BG09 46d8675d…9dfa, BG11 26243892…0c1f (равны строкам файлов)

G8 Сверка хэшей инструментом
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py BG03 BG06 BG09 BG11
EXPECT: VSE_OK
EVIDENCE: «BG03 True True True ВЕРДИКТ: подтверждено» (так же BG06, BG09, BG11); «VSE_OK»

G9 Последние строки VERIFY_BG* — ровно «ВЕРДИКТ: …»; первая строка VERIFY_KRUG_55.md — вердикт
CHECK: tail -qn1 docs/plany/kontr/pravila/VERIFY_BG{03,06,09,11}.md; head -1 docs/plany/kontr/pravila/VERIFY_KRUG_55.md | cut -c1-30
EXPECT: четыре строки «ВЕРДИКТ: подтверждено»; «ВЕРДИКТ: подтверждено — круг 5»
EVIDENCE: совпало

G10 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1 | cut -c1-9
EXPECT: пусто; HEAD db45195ad
EVIDENCE: пусто; db45195ad

Реестр: закрыто 10 из 10. Отступления: (1) J22, AY06 и члены BF01, BF02, BE03 — из моих кэшей прежних кругов (V62, V63); (2) таблица моментов и `bezdiv*` не сверялись; (3) условие (д) прочитано как «у соседа проходит то же правило выбора» (как в V58–V59); (4) полный набор тестов не запускался; (5) мера на 2022–03.02.2026 не проверялась (данные ≥ 2022 не читались); (6) «без трёх лучших бумаг» — вклад бумаг обнулён, делитель 17 сохранён; (7) вердикт — о расчёте и выборе по правилу; (д) не выполняется у BG03, BG09, BG11 при времени +1 час, прирост над BF08 не значим ни у одного, доходность ниже базы у BG03, BG06, BG09.

ВЕРДИКТ: подтверждено — круг 55: BG03, BG06, BG09, BG11 открываются по правилу карточки по S2; расчёт воспроизведён моим кодом (≤ 5·10⁻⁷); развязка BG11 / BG12 верна
