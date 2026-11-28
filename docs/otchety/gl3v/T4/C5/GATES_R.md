# GATES_R — лист Р5-T4C5R (гибрид C5: лестница, регистрация, счёт, R1, отчёты; kodir, автор T4; 28.11.2026)

Правила: `.claude/rules/polnota.md`, `templates/GATES.md`. Карточки — `C5_CARD_h{1,5,22}.md`; решения кодеров ступеней — `GATES_H1.md`, `GATES_H22.md`; Г0 — `G0.md`.
Код листа — `models_v2/gl3v/t4c5/{ladder,reg,run,rep}*.py`; тесты — `tests/test_gl3v_t4c5_{reg,run,rep}*.py`. Готовые модули `t4c5` не правятся.
Решения, уже принятые: K1 не регистрируется (79, ответа владельца нет); K2 не исполняется (Г0.3: 119 < 300); Λ1 — одно определение (78)/(85).

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Гейты до первой правки | `ls docs/otchety/gl3v/T4/C5/GATES_R.md` | файл есть | создан до кода (28.11) |
| G2 | Окончательная лестница по h (`ladder.py`) совпадает с разделом «правка кодера» в трёх карточках; K1, K1p не в списках регистрации; пометки мощности есть | `pytest tests/test_gl3v_t4c5_reg_ladder.py -q` | passed | 8 passed; 13 + 11 + 16 = 40 пар |
| G3 | Регистрация: сухой прогон ничего не пишет; `--write` пишет все пары один раз; повтор — отказ без записи; незаявленный id и K1 — отказ до записи | `pytest tests/test_gl3v_t4c5_reg.py -q` | passed | 13 passed (в `tmp_path`); боевой реестр не тронут, `--write` НЕ запускался |
| G4 | `params_sha` покрывает карточку, свод Д8, календарь; `code_sha` — пакет и `t4c2/rule.py`; мутанты ловятся | `pytest tests/test_gl3v_t4c5_reg.py -q` | passed | passed (мутации rule.py, ladder.py, карточки, свода, календаря пойманы); FIX и каналы входят в `inputs_of` — отдельного мутанта нет |
| G5 | Счёт dev (`run`): ворота «регистрация до счёта», запись ряда один раз, по `zapusk` | `pytest tests/test_gl3v_t4c5_run*.py -q` | passed | 197 passed (tests/test_gl3v_t4c5_*.py); dev h1/h5/h22 по zapusk ok rc 0; 40 пар зарегистрированы до счёта |
| G6 | R1 (p = 0,10) с контролями карточки, строка принятия — таблица | `pytest tests/test_gl3v_t4c5_run*.py -q` | passed | на dev ни одна ступень не принята (M1, M1w, Z1, Z2); контроли в C5_R1.csv |
| G7 | Full — только принятым | `pytest tests/test_gl3v_t4c5_run*.py -q` | passed | принятых нет, full-пар нет, F ≡ B0; тест «full только принятым» passed |
| G8 | Отчёты `C5_DEV.md`, `C5_FULL.md`, 2×2: `--write`/`--check` по снимку входов; неизвестный флаг — отказ | `pytest tests/test_gl3v_t4c5_rep*.py -q` | passed | 7 passed; rep --write/--check ok; --chek, --help — отказ rc 1 |
| G9 | `FIX_PREDLOZHENIE.md` — только при принятой ступени; FIX не тронут | `git status --short docs/otchety/gl3v/FIX` | пусто | принятого нет, предложение не пишется; новых правок FIX нет (только прежние staged A) |
| G10 | Файлы ≤ 200 строк, функции ≤ 40, тесты не пишут в боевой реестр | `wc -l`; общий прогон `tests/test_gl3v_t4c5_*` | passed | max 118 строк; 197 passed |

**Статус: готово.** G5–G10 закрыты; на dev ничего не принято, F ≡ B0 (по (47)).
