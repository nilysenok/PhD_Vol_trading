# GATES K15-16a — варианты круга 16 в JSON, толкования, тест-сверка (без счёта), 07.12.2026

G1. 12 JSON загружаются движком (K28, блок `nochnoj`) и равны таблице карточки.
CHECK: `python3 -m pytest tests/test_kontr_pr_krug16_karta.py -q -p no:cacheprovider -k "r_ravny or zagruzka or tablica"`
EXPECT: все прошли (12 + 12 + 1).
EVIDENCE: полный прогон файла: `31 passed in 0.76s`.

G2. `KARTOCHKA_16.json` — 12 вариантов по порядку, `popytka_nachalo` 653, `opredelenie`, `shkala`.
CHECK: `pytest ... -k spisok_i_klyuchi`
EXPECT: passed.
EVIDENCE: входит в полный прогон (31 passed).

G3. Толкования Р181–Р195 записаны в `KRUG_16_opredeleniya.md` (S1 z, S2 polosa, окно, открытие, 10 минут, первый час, рынок, тренд, семейства).
CHECK: `pytest ... -k tolkovaniya`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G4. Мутанты сверки пойманы (41 подмена полей).
CHECK: `pytest ... -k myutanty`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G5. Блоки S1 и S2 не равны ни одному прежнему варианту (322 варианта, без `R*`, `T*`); хэши 12 различны и отличны от прежних.
CHECK: `pytest ... -k "net_povtorov or heshi"`
EXPECT: passed.
EVIDENCE: входит в полный прогон.

G6. Только новые файлы владения; счёт не запускался; код движка не тронут.
CHECK: `git status --short moex_volatility/kontr/pravila`
EXPECT: пусто.
EVIDENCE: см. отчёт (вывод на момент отчёта). Вызывались только `variant.zagruzit` / `variant.hesh`.
