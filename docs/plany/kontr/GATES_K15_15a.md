# GATES K15-15a — варианты круга 15 в JSON, толкования, тест-сверка (без счёта), 06.12.2026

G1. 14 JSON загружаются движком (K27, блок `razryv_div`) и равны таблице карточки.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug15_karta.py -q -p no:cacheprovider -k "q_ravny or zagruzka or tablica"`
EXPECT: все прошли (14 + 14 + 1).
EVIDENCE: полный прогон файла: `35 passed in 0.59s`.

G2. `KARTOCHKA_15.json` — 14 вариантов по порядку, `popytka_nachalo` 625, `opredelenie`, `shkala`.
CHECK: `pytest ... -k spisok_i_klyuchi`
EXPECT: passed.
EVIDENCE: входит в полный прогон (35 passed).

G3. Толкования Р171–Р180 записаны в `KRUG_15_opredeleniya.md` (S1/S2, общие поля, время, Q12, Q13, Q14, семейства).
CHECK: `pytest ... -k tolkovaniya`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G4. Мутанты сверки пойманы (38 подмен полей).
CHECK: `pytest ... -k myutanty`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G5. Блоки S1 и S2 не равны ни одному прежнему варианту кругов 1–14; хэши 14 различны и отличны от прежних.
CHECK: `pytest ... -k "net_povtorov or heshi"`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G6. Только новые файлы владения; счёт не запускался; код движка не тронут.
CHECK: `git status --short moex_volatility/kontr/pravila` и `git status --short`
EXPECT: первый вывод пуст; новые файлы — Q01–Q14, KARTOCHKA_15.json, KRUG_15_opredeleniya.md, тест, этот файл.
EVIDENCE: первый вывод пуст. Во втором, кроме моих файлов, `M docs/plany/kontr/ZHURNAL.md` и `?? moex_volatility/kontr/out/` — не мои (посторонний процесс). Вызывались только `variant.zagruzit` / `variant.hesh`.
