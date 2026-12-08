# GATES K15-34 — варианты круга 34 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K50_K15_34.md`, раздел K15-34. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 11 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug34_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AL01…AL11 против KARTOCHKA_34.md; база = AK01 без веса = AK12 с `maks_signalov` 5; отличие только названное)
EVIDENCE: 38 passed in 0.50s

G2. Список и ключи KARTOCHKA_34.json (1065, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_34
EXPECT: зелёный
EVIDENCE: прошёл в составе 38 passed

G3. Толкования Р366… записаны
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р366–Р373)

G4. Хэши различны; мутанты падают
CHECK: test_heshi_11_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (11 различных хэшей, не равны AJ03, AK01, AK02, AK12; 42 подмены ловятся)

G5. Загрузчик движка читает все 11 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 11 passed

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1253 passed in 19.41s

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 11 AL-JSON, KARTOCHKA_34.json, KRUG_34_opredeleniya.md, тест, этот файл
EVIDENCE: мои — 11 AL-JSON, KARTOCHKA_34.json, KRUG_34_opredeleniya.md, тест, этот файл; прочее (K50: движок, тесты k50, GATES_K50) — не моё; счёт не запускался
