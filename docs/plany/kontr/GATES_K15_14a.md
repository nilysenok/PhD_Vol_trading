# GATES K15-14a — варианты круга 14 в JSON, толкования, тест-сверка (без счёта), 06.12.2026

G1. 14 JSON загружаются движком (K25, блок `rang`) и равны таблице карточки.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug14_karta.py -q -p no:cacheprovider -k "p_ravny or zagruzka or tablica"`
EXPECT: все прошли (14 + 14 + 1).
EVIDENCE: полный прогон файла: `35 passed in 0.63s`.

G2. `KARTOCHKA_14.json` — 14 вариантов по порядку, `popytka_nachalo` 597, `opredelenie`, `shkala`.
CHECK: `pytest ... -k spisok_i_klyuchi`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G3. Толкования Р159–Р170 записаны в `KRUG_14_opredeleniya.md` (S1/S2, N, недель, порог, рынок N, P14, P09, P10, семейства).
CHECK: `pytest ... -k tolkovaniya`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G4. Мутанты сверки пойманы (40 подмен полей).
CHECK: `pytest ... -k myutanty`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G5. Блоки S1 и S2 не равны ни одному прежнему варианту кругов 1–13 с тем же `den` и `dividendy`; хэши 14 различны и отличны от прежних.
CHECK: `pytest ... -k "net_povtorov or heshi"`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G6. Только новые файлы владения; счёт не запускался; код движка не тронут.
CHECK: `git status --short moex_volatility/kontr/pravila` и `git status --short`
EXPECT: первый вывод пуст; новые файлы — P01–P14, KARTOCHKA_14.json, KRUG_14_opredeleniya.md, тест, этот файл.
EVIDENCE: см. отчёт; вызывались только `variant.zagruzit` / `variant.hesh`.
