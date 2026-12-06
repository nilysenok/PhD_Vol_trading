# GATES K15-13a — варианты круга 13 в JSON, толкования, тест-сверка (без счёта), 06.12.2026

G1. 16 JSON загружаются движком и равны таблице карточки.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug13_karta.py -q -p no:cacheprovider -k "n_ravny or zagruzka or tablica"`
EXPECT: все прошли (16 + 16 + 1).
EVIDENCE: полный прогон файла: `39 passed in 0.68s`.

G2. `KARTOCHKA_13.json` — 16 вариантов по порядку, `popytka_nachalo` 565, `opredelenie`, `shkala`.
CHECK: `pytest ... -k spisok_i_klyuchi`
EXPECT: passed.
EVIDENCE: входит в `39 passed`.

G3. Толкования Р146–Р158 записаны в `KRUG_13_opredeleniya.md` (1w/1d, база cena, время в днях, рынок 200, тренд 200, тренд — нет, выход только по времени, N15, N16, семейства).
CHECK: `pytest ... -k tolkovaniya`
EXPECT: passed.
EVIDENCE: входит в `39 passed`.

G4. Мутанты сверки пойманы (33 подмены полей).
CHECK: `pytest ... -k myutanty`
EXPECT: passed.
EVIDENCE: входит в `39 passed`.

G5. Блоки S1 и S2 не равны ни одному прежнему варианту кругов 1–12 (278 файлов) с тем же `den` и `dividendy`; хэши 16 различны и отличны от прежних.
CHECK: `pytest ... -k "net_povtorov or heshi"`
EXPECT: passed.
EVIDENCE: входит в `39 passed`. Повторов нет.

G6. Только новые файлы владения; счёт не запускался.
CHECK: `git status --short`
EXPECT: новые файлы владения (N01–N16, KARTOCHKA_13.json, KRUG_13_opredeleniya.md, тест, этот файл); остальное — чужое (K25).
EVIDENCE: см. отчёт; `krug --karta 13` и расчёт показателей не вызывались, только `variant.zagruzit` / `variant.hesh`.
