# GATES K15-17a — варианты круга 17 в JSON, толкования, тест-сверка (без счёта), 07.12.2026

G1. 12 JSON загружаются движком (K28, блок `razryv_otkr`) и равны таблице карточки.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug17_karta.py -q -p no:cacheprovider -k "t_ravny or zagruzka or tablica"`
EXPECT: все прошли (12 + 12 + 1).
EVIDENCE: `25 passed, 6 deselected`; полный прогон файла: `31 passed in 0.75s`.

G2. `KARTOCHKA_17.json` — 12 вариантов по порядку, `popytka_nachalo` 677, `opredelenie`, `shkala`.
CHECK: `pytest ... -k spisok_i_klyuchi`
EXPECT: passed.
EVIDENCE: `1 passed, 30 deselected`.

G3. Толкования Р196–Р206 записаны в `KRUG_17_opredeleniya.md`.
CHECK: `pytest ... -k tolkovaniya`
EXPECT: passed.
EVIDENCE: `1 passed, 30 deselected`.

G4. Мутанты сверки пойманы (33 подмены полей).
CHECK: `pytest ... -k myutanty`
EXPECT: passed.
EVIDENCE: `1 passed, 30 deselected`.

G5. Блоки S1 и S2 не равны ни одному прежнему варианту (кроме соседнего круга 16 — R*); хэши 12 различны и отличны от прежних.
CHECK: `pytest ... -k "net_povtorov or heshi"`
EXPECT: passed.
EVIDENCE: `2 passed, 29 deselected`.

G6. Только новые файлы своего круга; счёт не запускался; код движка не тронут.
CHECK: `git status --short moex_volatility/kontr/pravila`
EXPECT: пусто; вызывались только `variant.zagruzit` / `variant.hesh`.
EVIDENCE: вывод пуст. Новые файлы: T01–T12.json, KARTOCHKA_17.json, KRUG_17_opredeleniya.md, тест, этот файл.
