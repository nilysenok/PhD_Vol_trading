# GATES K15-42 — варианты круга 42 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K59_K15_42.md`, раздел K15-42. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug42_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AT01…AT09 против KARTOCHKA_42.md; база = AR01; AT01–AT03 — `ves.tormoz` (вес 3,0 / 2,5 у AT01, AT02); AT04–AT06 — `otrasl_odin`; AT07–AT09 — `vchera_obem`)
EVIDENCE: 32 passed in 0.54s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_42.json (1221, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_42
EXPECT: зелёный
EVIDENCE: прошёл в составе 32 passed — ЗАКРЫТ

G3. Толкования записаны (нумерация с Р425)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р425–Р431) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли в составе 32 passed (9 различных хэшей; мутанты ловятся) — ЗАКРЫТ

G5. Загрузчик движка читает все 9 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 9 passed — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1518 passed in 24.47s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 9 AT-JSON, KARTOCHKA_42.json, KRUG_42_opredeleniya.md, тест, этот файл
EVIDENCE: мои — AT01–AT09.json, KARTOCHKA_42.json, KRUG_42_opredeleniya.md, tests/test_kontr_pr_krug42_karta.py, GATES_K15_42.md; счёт не запускался — ЗАКРЫТ

Реестр: закрыто 7 из 7.
