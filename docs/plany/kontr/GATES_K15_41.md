# GATES K15-41 — варианты круга 41 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K58_K15_41.md`, раздел K15-41. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug41_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AS01…AS09 против KARTOCHKA_41.md; база = AR01; одно поле по карточке; в AS04–AS06 у S1 `ili` заменён на `kvantil`, у S2 добавлен)
EVIDENCE: 32 passed in 0.54s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_41.json (1203, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_41
EXPECT: зелёный
EVIDENCE: прошёл в составе 32 passed — ЗАКРЫТ

G3. Толкования записаны (Р418…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р418–Р424) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (9 различных хэшей, не равны прежним базам; мутанты ловятся) — ЗАКРЫТ

G5. Загрузчик движка читает все 9 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 9 passed (первый прогон: 6 упало из-за моей ошибки в тесте — `ili` у S2 вне `kvantil` нет, как в AR01; тест исправлен, JSON не менялись) — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1486 passed in 23.51s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 9 AS-JSON, KARTOCHKA_41.json, KRUG_41_opredeleniya.md, тест, этот файл
EVIDENCE: мои — AS01–AS09.json, KARTOCHKA_41.json, KRUG_41_opredeleniya.md, tests/test_kontr_pr_krug41_karta.py, GATES_K15_41.md; счёт не запускался — ЗАКРЫТ

Реестр: закрыто 7 из 7.
