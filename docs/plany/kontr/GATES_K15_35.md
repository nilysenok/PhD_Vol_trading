# GATES K15-35 — варианты круга 35 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K51_K15_35.md`, раздел K15-35. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 11 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug35_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AM01…AM11 против KARTOCHKA_35.md; база = AJ03 + `zapret_korotkih` = AK12 с `maks_signalov` 5 = AL06 с `maks_signalov` вместо `maks_signalov_storony`; отличие только названное)
EVIDENCE: 38 passed in 0.50s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_35.json (1087, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_35
EXPECT: зелёный
EVIDENCE: прошёл в составе 38 passed — ЗАКРЫТ

G3. Толкования записаны (Р374…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р374–Р381) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_11_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (11 различных хэшей, не равны AJ03, AK01, AK12, AL01, AL06; 41 подмена ловится) — ЗАКРЫТ

G5. Загрузчик движка читает все 11 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 11 passed — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1291 passed in 19.49s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 11 AM-JSON, KARTOCHKA_35.json, KRUG_35_opredeleniya.md, тест, этот файл
EVIDENCE: мои — 11 AM-JSON, KARTOCHKA_35.json, KRUG_35_opredeleniya.md, тест, этот файл; прочее (K51, K40e) — не моё; счёт не запускался — ЗАКРЫТ
