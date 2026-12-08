# GATES K15-37 — варианты круга 37 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K54_K15_37.md`, раздел K15-37. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug37_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AO01…AO09 против KARTOCHKA_37.md; AO01–AO03 = AK12 + `porog_likvid`; AO04–AO09 — блоки `polosa_chas` / `polosa_den`)
EVIDENCE: 26 passed in 0.58s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_37.json (1131, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_37
EXPECT: зелёный
EVIDENCE: прошёл в составе 26 passed — ЗАКРЫТ

G3. Толкования записаны (Р390…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р390–Р396) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_9_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (9 различных хэшей, не равны AJ03, AK01, AK12, AL01, AN01, AH01; 40 подмен ловится) — ЗАКРЫТ

G5. Загрузчик движка читает все 9 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 9 passed — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1358 passed in 22.88s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 9 AO-JSON, KARTOCHKA_37.json, KRUG_37_opredeleniya.md, тест, этот файл
EVIDENCE: мои — 9 AO-JSON, KARTOCHKA_37.json, KRUG_37_opredeleniya.md, tests/test_kontr_pr_krug37_karta.py, этот файл; счёт не запускался — ЗАКРЫТ
