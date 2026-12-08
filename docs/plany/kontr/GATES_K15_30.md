# GATES K15-30 — варианты круга 30 в JSON (без счёта), 08.12.2026

G1. 12 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug30_karta.py -q -p no:cacheprovider
EXPECT: все тесты зелёные (AH01…AH12 против KARTOCHKA_30.md; AH09–AH12 отличаются от AF05 только названным в таблице)
EVIDENCE: 33 passed in 0.50s

G2. Список и ключи KARTOCHKA_30.json (969, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_30
EXPECT: зелёный
EVIDENCE: прошёл в составе 33 passed

G3. Толкования Р333… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р333–Р340)

G4. Хэши различны; мутанты падают
CHECK: test_heshi_12_razlichny, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (≈55 подмен; 12 различных хэшей)

G5. Загрузчик движка читает все 12 (без счёта)
CHECK: variant.zagruzit + variant.hesh для AH01…AH12
EXPECT: без ошибок
EVIDENCE: ok; AH01 a159946d, AH05 ec31ee40, AH09 08c90813, AH12 63ab32ad

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1089 passed in 17.72s

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: новые файлы только из списка владения
EVIDENCE: мои — 12 AH-JSON, KARTOCHKA_30.json, KRUG_30_opredeleniya.md, тест, этот файл; счёт не запускался
