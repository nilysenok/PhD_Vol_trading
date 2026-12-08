# GATES K15-33 — варианты круга 33 в JSON (без счёта), 08.12.2026

G1. 12 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug33_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (AK01…AK12 против KARTOCHKA_33.md; база = AJ03 плюс `zapret_korotkih`, отличие только названное)
EVIDENCE: 41 passed in 0.51s

G2. Список и ключи KARTOCHKA_33.json (1041, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_33
EXPECT: зелёный
EVIDENCE: прошёл в составе 41 passed

G3. Толкования Р358… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р358–Р365)

G4. Хэши различны; мутанты падают
CHECK: test_heshi_12_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (12 различных хэшей, не равны AJ01, AJ03; 46 подмен ловятся)

G5. Загрузчик движка читает все 12 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 12 passed; хэши AK01 7001fdad, AK02 41f77af5, AK03 a5eebc1e, AK08 1b97351a, AK12 9ebeefac

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1215 passed in 19.34s

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 12 AK-JSON, KARTOCHKA_33.json, KRUG_33_opredeleniya.md, тест, этот файл
EVIDENCE: мои — 12 AK-JSON, KARTOCHKA_33.json, KRUG_33_opredeleniya.md, тест, этот файл; прочее (K49: движок, тесты k49, GATES_K49) — не моё; счёт не запускался
