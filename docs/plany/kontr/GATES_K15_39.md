# GATES K15-39 — варианты круга 39 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K56_K15_39.md`, раздел K15-39. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug39_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AQ01…AQ09 против KARTOCHKA_39.md; база = AP07 + вес; новое поле у обеих стратегий)
EVIDENCE: 32 passed in 0.52s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_39.json (1167, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_39
EXPECT: зелёный
EVIDENCE: прошёл в составе 32 passed — ЗАКРЫТ

G3. Толкования записаны (Р404…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р404–Р410) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (9 различных хэшей, не равны прежним базам; 33 подмены ловятся) — ЗАКРЫТ

G5. Загрузчик движка читает все 9 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 9 passed — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1422 passed in 22.59s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 9 AQ-JSON, KARTOCHKA_39.json, KRUG_39_opredeleniya.md, тест, этот файл
EVIDENCE: мои — AQ01–AQ09.json, KARTOCHKA_39.json, KRUG_39_opredeleniya.md, tests/test_kontr_pr_krug39_karta.py, GATES_K15_39.md; счёт не запускался — ЗАКРЫТ

Реестр: закрыто 7 из 7.
