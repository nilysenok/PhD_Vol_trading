# GATES K15-31 — варианты круга 31 в JSON (без счёта), 08.12.2026

G1. 12 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug31_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (AI01…AI12 против KARTOCHKA_31.md; S1 базы = S1 AH09, S2 = S2 AF05 там, где карточка не меняет)
EVIDENCE: 42 passed in 0.51s

G2. Список и ключи KARTOCHKA_31.json (993, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_31
EXPECT: зелёный
EVIDENCE: прошёл в составе 42 passed

G3. Толкования Р341… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р341–Р349)

G4. Хэши различны; мутанты падают
CHECK: test_heshi_12_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (≈55 подмен; 12 различных хэшей)

G5. Загрузчик движка читает все 12 (без счёта)
CHECK: test_zagruzka_dvizhkom (variant.zagruzit + variant.hesh)
EXPECT: без ошибок
EVIDENCE: ok; AI01 6c1fa6b6, AI03 0bd8ba84, AI07 2d44125d, AI09 24f22754, AI12 abb95fc2

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1131 passed in 18.44s

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: новые файлы только из списка владения
EVIDENCE: мои — 12 AI-JSON, KARTOCHKA_31.json, KRUG_31_opredeleniya.md, тест, этот файл; прочее (K47: движок, GATES_K47) — не моё; счёт не запускался
