# GATES K15-36 — варианты круга 36 в JSON (без счёта), 08.12.2026

Задание: `docs/plany/kontr/zadaniya/K53_K15_36_K52.md`, раздел K15-36. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 11 JSON = таблицы карточки
CHECK: python3 -m pytest tests/test_kontr_pr_krug36_karta.py -q -p no:cacheprovider
EXPECT: все зелёные (AN01…AN11 против KARTOCHKA_36.md; AN01–AN03 = AL01 + `dolya_oborota`; база = AJ03 + `zapret_korotkih`; AN04–AN08: пороги основного условия из таблицы, у `ili` свой `porog_storon` 2,5 / 2,0)
EVIDENCE: 41 passed in 0.52s — ЗАКРЫТ

G2. Список и ключи KARTOCHKA_36.json (1109, s_dividendami, kalendarnaya, 3)
CHECK: тест test_spisok_i_klyuchi_kartochki_kruga_36
EXPECT: зелёный
EVIDENCE: прошёл в составе 41 passed — ЗАКРЫТ

G3. Толкования записаны (Р382…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р382–Р389) — ЗАКРЫТ

G4. Хэши различны; мутанты падают
CHECK: test_heshi_11_razlichny_i_otlichny_ot_baz, test_myutanty_kartochek_pojmany
EXPECT: зелёные
EVIDENCE: прошли (11 различных хэшей, не равны AJ03, AK01, AK12, AL01, AL06, AM01; 46 подмен ловится) — ЗАКРЫТ

G5. Загрузчик движка читает все 11 (без счёта)
CHECK: test_zagruzka_dvizhkom
EXPECT: без ошибок
EVIDENCE: 11 passed — ЗАКРЫТ

G6. Прежние тесты карточек не падают от новых файлов
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1332 passed in 21.91s — ЗАКРЫТ

G7. Владение, счёт не запускался
CHECK: git status --short
EXPECT: мои новые файлы — только 11 AN-JSON, KARTOCHKA_36.json, KRUG_36_opredeleniya.md, тест, этот файл
EVIDENCE: мои — 11 AN-JSON, KARTOCHKA_36.json, KRUG_36_opredeleniya.md, tests/test_kontr_pr_krug36_karta.py, этот файл; прочее (K52, K53) — не моё; счёт не запускался — ЗАКРЫТ
