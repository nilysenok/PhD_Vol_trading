# GATES K15-38 — варианты круга 38 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K55_K15_38.md`, раздел K15-38. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug38_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AP01…AP09 против KARTOCHKA_38.md; база = AJ03 + `zapret_korotkih` = AK12 с `maks_signalov` 5, без веса; новое поле у обеих стратегий)
EVIDENCE: 32 passed in 0.53s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_38.json (1149, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_38
EXPECT: зелёный
EVIDENCE: прошёл в составе 32 passed — ЗАКРЫТ

G3. Толкования записаны (Р397…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р397–Р403) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (9 различных хэшей, не равны AJ03, AK01, AK12, AL01, AL06, AM01, AN04, AO01; 29 подмен ловится) — ЗАКРЫТ

G5. Загрузчик движка читает все 9 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 9 passed — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1390 passed in 22.19s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 9 AP-JSON, KARTOCHKA_38.json, KRUG_38_opredeleniya.md, тест, этот файл
EVIDENCE: мои — AP01–AP09.json, KARTOCHKA_38.json, KRUG_38_opredeleniya.md, tests/test_kontr_pr_krug38_karta.py, GATES_K15_38.md; счёт не запускался — ЗАКРЫТ

Реестр: закрыто 7 из 7.
