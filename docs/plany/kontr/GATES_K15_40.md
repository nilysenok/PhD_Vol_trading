# GATES K15-40 — варианты круга 40 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K57_K15_40.md`, раздел K15-40. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug40_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AR01…AR09 против KARTOCHKA_40.md; база = AQ08 с весом 2,6 / 2,2; новое поле у обеих стратегий)
EVIDENCE: 32 passed in 0.55s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_40.json (1185, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_40
EXPECT: зелёный
EVIDENCE: прошёл в составе 32 passed — ЗАКРЫТ

G3. Толкования записаны (Р411…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р411–Р417) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (9 различных хэшей, не равны прежним базам; мутанты ловятся) — ЗАКРЫТ

G5. Загрузчик движка читает все 9 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 9 passed — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1454 passed in 24.34s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 9 AR-JSON, KARTOCHKA_40.json, KRUG_40_opredeleniya.md, тест, этот файл
EVIDENCE: мои — AR01–AR09.json, KARTOCHKA_40.json, KRUG_40_opredeleniya.md, tests/test_kontr_pr_krug40_karta.py, GATES_K15_40.md; счёт не запускался — ЗАКРЫТ

Реестр: закрыто 7 из 7.
