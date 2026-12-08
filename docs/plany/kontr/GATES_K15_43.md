# GATES K15-43 — варианты круга 43 в JSON, списки `bez_bumag` (без счёта круга), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K60_K15_43.md`, раздел K15-43. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug43_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AU01…AU09 против KARTOCHKA_43.md; база = AR01; AU01–AU03 — `sklonnost`; AU04–AU06 — `bez_bumag`; AU07–AU09 — `filtr_korotkih`)
EVIDENCE: 37 passed in 0.52s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_43.json (1239, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_43
EXPECT: зелёный
EVIDENCE: прошёл в составе 37 passed — ЗАКРЫТ

G3. Толкования записаны (нумерация с Р432); в них таблица Σ_i, n_i по 17 бумагам S1 и S2 и три списка
CHECK: тесты test_tolkovaniya_zapisany, test_tablica_i_spiski_v_tolkovaniyah
EXPECT: зелёные
EVIDENCE: прошли (Р432–Р440) — ЗАКРЫТ

G4. Списки в JSON равны записанным в толкованиях и правилу карточки по таблице; число сделок AR01 по таблице — 60 / 55
CHECK: тесты test_spiski_ravny_pravilu_i_tolkovaniyam (AU04–AU06), test_tablica_i_spiski_v_tolkovaniyah, test_pravilo_spiskov_myutanty
EXPECT: зелёные
EVIDENCE: прошли (суммы n_i 60 / 55; правило проверено на синтетической таблице: Σ = 0, n = 2, n = 0, ничья) — ЗАКРЫТ

G5. Σ_i и n_i посчитаны кодом движка на разработке (AR01, следующий бар, на единицу веса, после комиссии), данные ≥ 2022 не читались
CHECK: PYTHONPATH=. python3 <scratchpad>/k15_43/spiski.py (внутри — assert: последний бар < 2022-01-01); суммы n_i = 60 / 55
EXPECT: n_i: S1 60, S2 55
EVIDENCE: скрипт отработал без assert; суммы n_i S1 60, S2 55 (проверено тестом G4) — ЗАКРЫТ

G6. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли в составе 37 passed (9 различных хэшей; 40 мутантов ловятся) — ЗАКРЫТ

G7. Загрузчик движка читает все 9 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 9 passed — ЗАКРЫТ

G8. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1555 passed in 23.89s — ЗАКРЫТ

G9. Владение, счёт круга не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 9 AU-JSON, KARTOCHKA_43.json, KRUG_43_opredeleniya.md, тест, этот файл
EVIDENCE: мои — AU01–AU09.json, KARTOCHKA_43.json, KRUG_43_opredeleniya.md, tests/test_kontr_pr_krug43_karta.py, GATES_K15_43.md; `krug --karta 43` не запускался — ЗАКРЫТ

Реестр: закрыто 9 из 9.
