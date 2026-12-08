# GATES K15-32 — варианты круга 32 в JSON (без счёта), 08.12.2026

G1. 12 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug32_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (AJ01…AJ12 против KARTOCHKA_32.md; AJ01 = AI02 и AJ02 = AI01 плюс `zapret_korotkih`; база S1 AH09, S2 AF05)
EVIDENCE: 43 passed in 0.52s

G2. Список и ключи KARTOCHKA_32.json (1017, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_32
EXPECT: зелёный
EVIDENCE: прошёл в составе 43 passed

G3. Толкования Р350… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р350–Р357)

G4. Хэши различны; мутанты падают
CHECK: test_heshi_12_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (12 различных хэшей, не равны AH09, AF05, AI01, AI02; 53 подмены ловятся)

G5. Загрузчик движка читает все 12 (без счёта)
CHECK: test_zagruzka_dvizhkom (variant.zagruzit + variant.hesh)
EXPECT: без ошибок
EVIDENCE: ok; AJ01 31694dc5, AJ02 1c73c77e, AJ03 8e2129c9, AJ07 38205e4e, AJ09 cb618e18, AJ12 c0c8973b (AI02 de702f89 — иной)

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1174 passed in 17.51s

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: новые файлы только из списка владения (AJ-JSON, KARTOCHKA_32.json, KRUG_32_opredeleniya.md, тест, этот файл)
EVIDENCE: мои — 12 AJ-JSON, KARTOCHKA_32.json, KRUG_32_opredeleniya.md, тест, этот файл; прочее (K48: движок, GATES_K48, тесты k48) — не моё; счёт не запускался
