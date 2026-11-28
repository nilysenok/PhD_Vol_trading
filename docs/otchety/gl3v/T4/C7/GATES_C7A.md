# GATES — Р5-C7A (K7-1…K7-4), 29.11.2026

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Загрузчик: ряды ядра/каналов по явному id, sha, блок скачков (101), dev ≤ 2021-12-31, закрытые пары t⁺ < D | `python3 -m pytest tests/test_gl3v_t4c7_a_inputs.py -q` | 14 passed | 14 passed |
| G2 | Г0 h1/h5/h22: первая дата, пул по месяцам, доля активных строк | `python3 -m pytest tests/test_gl3v_t4c7_a_g0.py -q` | 6 passed | 6 passed |
| G3 | Блоки h1: PIT-перцентиль, z1, стандартизация по T, сдвиг 252 без переноса, перестановки по 22 | `python3 -m pytest tests/test_gl3v_t4c7_a_feat.py -q` | 13 passed | 13 passed |
| G4 | Г1.1–Г1.3: дубли, покрытие, МНК со свободными членами, частный R² по закрытым парам | `python3 -m pytest tests/test_gl3v_t4c7_a_g1.py -q` | 14 passed | 14 passed |
| G5 | Документы Г: `G_h1.md`, `G_h5.md`, `G_h22.md` пересобираются | `python3 -m models_v2.gl3v.t4c7.g1 --write`; `python3 -m models_v2.gl3v.t4c7.g0 --write` | rc 0, 3 файла | rc 0; 171/76/75 строк |
| G6 | Файлы ≤ 300 строк, компиляция | `python3 -m py_compile models_v2/gl3v/t4c7/{inputs,g0,feat_h1,g1}.py tests/test_gl3v_t4c7_a_*.py`; `wc -l` | ok; inputs 240, g1 207 | ok |
| G7 | Правка кодера в карточках h1, h5, h22 (разд. 11) | `grep -c "Р5-C7A" docs/otchety/gl3v/T4/C7/C7_CARD_h*.md` | по 1 | выполнено |
| G8 | Самопроверка мутациями автора (не вместо тестировщика) | `scratchpad/c7a/mut_a.py` | 12 из 12 пойманы | 11 сразу, 1 (k=251) выжил — добавлен тест, пойман |

Закрыто 8 из 8. Мутанты карточек пишет отдельный тестировщик.
