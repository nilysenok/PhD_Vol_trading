# GATES_V54 — независимая проверка круга 45 и кандидатов AW01, AW02, AW05, AW06, AW09 (09.12.2026, 02:08 по `date`)

S = /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad (скрипты — S/v54/; AR01 и мой I06 — кэш S/v53/kesh.pkl); запуск из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr, `python3`. Перед G2: `python3 S/v54/kalibr54.py` (кэш S/v54/chleny.pkl). Логи — S/v54/*.log.

G1 Мои члены I06, I09, J22 (закрытие t), AH04 (оба исполнения) против KRUG_9 / KRUG_10 / KRUG_30
CHECK: python3 S/v54/kalibr54.py | tail -1
EXPECT: расхождений > 1e-6: 0
EVIDENCE: «расхождений > 1e-6: 0» (72 + 36 сравнений на S1 и S2; максимум 4,7·10⁻⁹; число сделок I09 206, J22 139, AH04 1716 / 4686) (S/v54/kalibr54.log)

G2 Девять сборок AW против KRUG_45*.csv (оба столбца, S1 и S2)
CHECK: python3 S/v54/sverka54.py | grep -E "==|расхождений"
EXPECT: все максимумы < 1e-6; расхождений > 1e-6: 0
EVIDENCE: «pokaz 3.33e-08 (324); bez 4.63e-09 (72); gody 4.92e-10 (252); pol 4.87e-07 (72); tik 4.6e-09 (2448); kor 2.26e-10 (294); расхождений > 1e-6: 0» (S/v54/sverka54.log)

G3 JSON AW01–AW09 и KARTOCHKA_45.json против карточки
CHECK: python3 S/v54/json54.py | tail -1
EXPECT: несовпадений: 0
EVIDENCE: «несовпадений: 0» (S/v54/json54.log)

G4 Условия (а)(б)(е), прирост без трёх лучших дней над AV07, выбор по правилу карточки, числа задания
CHECK: python3 S/v54/analiz54a.py | grep -E "открывается"
EXPECT: AW02 (S1), AW01 (S2) — другой член; AW05 (S1), AW06 (S2) — среднее трёх; AW09 (S1) — третий ряд
EVIDENCE: «indeks S1: AW02; indeks S2: AW01; tri S1: AW05; tri S2: AW06; shok S1: AW09»; приросты +0,0452 / +0,0555 / +0,0570 / +0,0816 / +0,1674; AV07 мой 1,2888 / 1,0828; 16 строк задания совпали (S/v54/analiz54a.log)

G5 Разбор: корреляции членов, вклад в Шарп и «Просадку», AW09 (доля AH04, концентрация, вход на бар позже)
CHECK: python3 S/v54/analiz54a.py | sed -n '/A3/,$p'
EXPECT: выполняется без ошибок; числа внесены в VERIFY_KRUG_45.md и VERIFY_AW*.md
EVIDENCE: код возврата 0; корреляции I06–I09 0,918, I06–J22 0,785, I09–J22 0,825; AH04–AR01 +0,040; доля AH04 13,7 %; LSRG / IRAO / OGKB 39 / 31 / 20 %; без них AW09 1,4012 / 1,2331; AH04 на бар позже Шарп −0,333 (в задании −0,46: не воспроизведено, записано в отчёт); AW09 с таким AH04 1,3047 / 1,1223 (S/v54/analiz54a.log)

G6 Хрупкость пяти кандидатов и парный бутстрап прироста над AV07
CHECK: python3 S/v54/analiz54b.py
EXPECT: выполняется без ошибок; таблица внесена в VERIFY_KRUG_45.md
EVIDENCE: код возврата 0; p (Δ без трёх ≤ 0): AW02 0,280, AW01 0,326, AW05 0,089, AW06 0,175, AW09 0,147; AW09 вторая половина −0,026, 2021 −0,51 (S/v54/analiz54b.log)

G7 Мутанты моего кода ловятся сверкой
CHECK: python3 S/v54/mut54.py
EXPECT: правильный код |Δ| < 1e-6; каждый мутант даёт |Δ| ≥ 1e-4, кроме тех, что названы
EVIDENCE: правильный код ≤ 7,1·10⁻¹¹; ловятся: AH04 «цель с бара сигнала» +10,8, «без maks_signalov» −0,154, J22 «режим по t+1» −0,069, сборка «без знака» (экспозиция 0,0117), «вес AH04 = 0» −0,148; **не ловится** J22 «≤ вместо <» (на разработке нет баров с отношением ровно 1,0) (S/v54/mut54.log)

G8 Хэши пяти кандидатов (sha_koda, sha_dannyh, sha_varianta_json = `hesh_json` сборки)
CHECK: PYTHONPATH=. python3 S/v53/hash53.py AW01 AW02 AW05 AW06 AW09
EXPECT: три хэша на кандидата равны строкам VERIFY_AW*.md
EVIDENCE: sha_koda b1ccc9d2…b14a, sha_dannyh dff1ea63…3665; sha_varianta_json AW01 2a28a9a1…1f91, AW02 9163eced…7a3a, AW05 6c40717d…912e, AW06 2785faaa…482a, AW09 4fd464d9…a9e1 — записаны в файлы (S/v54/hash54.log)

G9 Сверка хэшей инструментом
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AW01 AW02 AW05 AW06 AW09
EXPECT: VSE_OK
EVIDENCE: пять строк «True True True ВЕРДИКТ: подтверждено»; «VSE_OK»

G10 Последние строки VERIFY_AW*.md — ровно «ВЕРДИКТ: …»; первая строка VERIFY_KRUG_45.md — вердикт
CHECK: for f in AW01 AW02 AW05 AW06 AW09; do tail -1 docs/plany/kontr/pravila/VERIFY_$f.md; done; head -1 docs/plany/kontr/pravila/VERIFY_KRUG_45.md | cut -c1-30
EXPECT: пять раз «ВЕРДИКТ: подтверждено»; «ВЕРДИКТ: подтверждено — круг 45»
EVIDENCE: пять раз «ВЕРДИКТ: подтверждено»; «ВЕРДИКТ: подтверждено — круг 45»

G11 Код и тесты не менялись, коммитов нет
CHECK: git status --short | grep -v "^??"; git log --oneline | head -1
EXPECT: пусто; HEAD 4b6a11dee
EVIDENCE: пусто; 4b6a11dee

Реестр: закрыто 11 из 11. Отступления: (1) мои I09, J22, AH04 написаны заново (прежнего кода проверок в рабочем каталоге нет); (2) «средняя сделка» сборки считается плоско по всем сделкам членов — иная агрегация AH04 числа автора не даёт (в `VERIFY_KRUG_45.md`); (3) AH04 «на бар позже» — моё прочтение (вход по открытию b + 2), число −0,333 вместо −0,46 из задания; (4) мутант J22 «≤» не ловится (G7); (5) пробы честности не запускались — новых полей движка нет.
ВЕРДИКТ: подтверждено — круг 45 и кандидаты AW01, AW02, AW05, AW06, AW09 воспроизведены моим кодом; выбор автора верен; прирост над AV07 не значим, AW09 хрупок
