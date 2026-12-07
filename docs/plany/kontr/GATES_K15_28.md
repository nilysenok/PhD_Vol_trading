# GATES K15-28 — варианты круга 28 в JSON (без счёта), 08.12.2026

G1. 12 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug28_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (AF01…AF12 против KARTOCHKA_28.md, S1 AF01–AF08 = S1 AC01, загрузчик K42)
EVIDENCE: 43 passed (первый прогон: 1 failed — токены толкований в тесте; исправлен в тесте)

G2. Список и ключи KARTOCHKA_28.json (921, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_28
EXPECT: зелёный
EVIDENCE: прошёл в составе 43 passed

G3. Толкования Р315… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р315–Р323)

G4. Хэши различны; мутанты падают
CHECK: test_heshi_12_razlichny_i_otlichny_ot_prezhnih, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (≈55 подмен; 12 различных хэшей, не равных прежним)

G5. Загрузчик движка читает все 12 (без счёта)
CHECK: variant.zagruzit + variant.hesh для AF01…AF12
EXPECT: без ошибок
EVIDENCE: ok; AF01 bfa4bf20, AF05 1be511fe, AF09 df4ad0e4, AF12 c6d75f7d

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1015 passed in 20.79s

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: новые файлы только из списка владения (AF*.json, KARTOCHKA_28.json, KRUG_28_opredeleniya.md, тест, этот файл)
EVIDENCE: мои — 12 AF-JSON, KARTOCHKA_28.json, KRUG_28_opredeleniya.md, тест, этот файл; остальное в статусе — лист K42 и прежнее; счёт не запускался
