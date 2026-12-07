# GATES K15-29 — варианты круга 29 в JSON (без счёта), 08.12.2026

G1. 12 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug29_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (AG01…AG12 против KARTOCHKA_29.md; AG01–AG10 отличаются от AF05 только полями отбора; AG11/AG12 — только ves)
EVIDENCE: 41 passed in 0.50s

G2. Список и ключи KARTOCHKA_29.json (945, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_29
EXPECT: зелёный
EVIDENCE: прошёл в составе 41 passed

G3. Толкования Р324… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р324–Р332)

G4. Хэши различны; мутанты падают
CHECK: test_heshi_12_razlichny_i_otlichny_ot_af05, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (≈55 подмен; 12 различных хэшей)

G5. Загрузчик движка читает все 12 (без счёта)
CHECK: variant.zagruzit + variant.hesh для AG01…AG12
EXPECT: без ошибок
EVIDENCE: ok; AG01 f15d09eb, AG05 734bdc61, AG09 947ede97, AG11 3b208a46, AG12 5104ee93

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1056 passed in 17.63s

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: новые файлы только из списка владения
EVIDENCE: мои — 12 AG-JSON, KARTOCHKA_29.json, KRUG_29_opredeleniya.md, тест, этот файл; прочее (zadaniya/K15_29.md, out/) — не моё; счёт не запускался
