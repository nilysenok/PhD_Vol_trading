# GATES — лестница HAR-J снизу, h = 5 (04.12.2026)

Исполнитель: kodir; независимой проверки в этой выдаче нет (отдельный шаг).

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Регистрация 7 пар (id, h = 5) до первого ряда | `python3 -m models_v2.gl3v.harj_h5.run --check` (проверяет время регистрации раньше рядов); `grep -c LS.H5 docs/otchety/gl3v/REESTR.csv` | ok; 14 строк (7 reg + 7 res) | `--check`: «регистрация, выбор, ряды и выходы совпадают с пересборкой: ok»; grep: 14; регистрация 11:25:39, первый ряд dev 11:25:45; пар 3523 → 3530, N 40204 → 40211 |
| G2 | Контроли воспроизведения K1–K5 до счёта, К6 после выбора | `python3 -m models_v2.gl3v.harj_h5.run --controls`; раздел 6 REZULTAT.md | максимум \|Δf\| ≤ 1e-9; М17 готовой точной 0,6334 | K2 L2, K3 S1, K4 E1, K5 K1: \|Δf\| = 0,00e+00; К1: расхождение метрики 5,55e-17; К6: 0,6333796, округление 0,6334 — ok |
| G3 | Выбор = первая снизу допущенная ступень с М17 full ≤ 0,740, записан до full остальных | `--check`; `stat` времён VYBOR.md и full 3, 4, 5 | ступень 2; VYBOR раньше full 3, 4, 5 | VYBOR 11:25:46 (ступень 2, М17 full 0,6311175); full 3, 4, 5 записаны в 11:25:47; `--check` ok |
| G4 | Нет данных 2026 в выходах, окно full ≤ 31.12.2025 по дате прогноза | `grep -E '2026-0[1-9]\|2026-1[0-2]-' STUPENI.csv GODA.csv RAZLOZHENIE.csv` и тест `test_dates_beyond_2025_in_a_series_are_refused` | пусто; тест зелёный | в CSV нет дат 2026 (в MD — только время записи 2026-12-04); тест в 69 passed |
| G5 | Выходы: STUPENI, RAZLOZHENIE, VYBOR, GODA, REZULTAT, ZAMENY, MANIFEST | `ls docs/plany/harj/H5` | все файлы есть | GODA.csv, MANIFEST.json, RAZLOZHENIE.csv, REZULTAT.md, STUPENI.csv, VYBOR.md, ZAMENY.csv (+ GATES.md) |
| G6 | Числа выходов = пересчёт из рядов; `--check` ничего не пишет | `--check` и сравнение `stat` до и после | ok; метки и размеры не изменились | ok; «check ничего не записал» (diff пуст) |
| G7 | Тесты: известный ответ МНК в трёх формах, «закрыто + 1», фильтр 1а/1б, порядок выбора, мутанты | `OMP_NUM_THREADS=2 python3 -m pytest tests/test_gl3v_harj_h5_card.py tests/test_gl3v_harj_h5_engine.py tests/test_gl3v_harj_h5_run.py -q` | все зелёные | 69 passed |
| G8 | Мутанты пойманы: «закрыто+1» (обучение, σ̂²), фильтр снят, границы по выборке прогноза, argmin, ворота по dev, обход без остановки, full раньше VYBOR, ряд раньше регистрации, подмена числа / слова / VYBOR | тесты `test_mutant_*`, `test_mutants_of_selection_are_caught_by_check` | падают на мутанте, проходят на правке | входят в 69 passed |
| G9 | Карточка не менялась | `test_card_is_the_committed_one`; `git diff --stat docs/plany/harj/LESTNICA_SNIZU.md` | sha карточки = коммит 8314e2ffc; diff пуст | тест зелёный; diff пуст |
| G10 | Раздел результата: первая строка — ступень, М17 full, коридор; отступления | `head -1 REZULTAT.md` | «Выбрана ступень H5-2 …; НЕ в коридоре 0.703–0.740» | совпало |

Закрыто 10 из 10. ABANDON нет. Ограничение: тесты написал автор кода (карточка требует иного исполнителя) — раскрыто в REZULTAT.md, раздел 8.
