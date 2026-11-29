# GATES_K8E — листы K8-5 (отчёт dev) и K8-6 (full принятых) цикла 8 (kodir, автор T4, 29.11.2026; правка кодера)

**Своя ошибка (первой строкой).** Несколько раз набрал запрещённые формы шелла: пустой heredoc (два раза) и перенаправление `2>&1` (несколько раз, у `run_full`, `pytest`). Данных, кода и реестра они не затронули (пустой heredoc ничего не выполнял; остальное — обычные запуски).

Запуск CHECK — из корня рабочей копии. Файлы: `models_v2/gl3v/t4c8/{rep,rep_dec,rep_tab,rep_full,run_full,reg_full}.py`; тесты `tests/test_gl3v_t4c8_e_{rep,full}.py`; отчёты `T4/C8/C8_DEV.md`, `C8_FULL.md` + CSV. Реестр: закрыто 8 из 8; ABANDON 0; pending 0. FIX не выпускался; `reg.py`, `ladder.py` и прочие файлы `code_sha` не правились.

G1 — отчёт dev = пересборка по рядам единиц; решение R1 сверено с бегуном.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c8.rep --check dev
EXPECT: ok (только проверка)
EVIDENCE: ok (только проверка); решения: h1 HH½, h5 P5½, h22 M22 = итог бегуна (тест `test_real_report_decisions_equal_runner`)

G2 — `--check` не пишет; подменённое число ловится; `--write` не затирает иное содержимое.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_e_rep.py
EXPECT: passed, 0 failed
EVIDENCE: 14 passed (в одном прогоне с G5: 31 passed)

G3 — решение по h на синтетике совпадает с R1 (`t4c2/rule.py`) и правилам карточек; (42) идёт против ANC и останавливается на первом непрошедшем; (92).
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_e_rep.py -k "decision or chain or decide or nothing"
EXPECT: passed, 0 failed
EVIDENCE: passed (входит в G2)

G4 — full считается только для принятых; регистрация до счёта; новые файлы без перезаписи.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_e_full.py
EXPECT: passed, 0 failed
EVIDENCE: 17 passed

G5 — оба набора тестов вместе.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_e_rep.py tests/test_gl3v_t4c8_e_full.py
EXPECT: passed, 0 failed
EVIDENCE: 31 passed in 6.6s

G6 — full-пары зарегистрированы до счёта, `code_sha` равен серии `.r2` (замыкание dev не менялось), результаты записаны.
CHECK: grep "T4C8H.*\.F\.full" docs/otchety/gl3v/REESTR.csv | cut -c1-60; python3 -W ignore -m models_v2.gl3v.t4c8.run --dry-run
EXPECT: 6 строк (reg, затем res на h = 1, 5, 22); `code_sha` 2025a83e1d30…; dry-run ок
EVIDENCE: 6 строк, reg раньше res; code_sha 2025a83e1d30…; dry-run: ок (sha сходятся)

G7 — файлы full новые, dev-часть побитно равна ряду F единицы dev.
CHECK: ls data/regen/gl3v/T4 | grep F.full; python3 -W ignore -m models_v2.gl3v.t4c8.run_full --dry-run 22
EXPECT: три файла `T4C8H{1,5,22}.F.full_h*.parquet`; dry-run ок
EVIDENCE: три файла по 39 488 строк; dry-run ок на h = 1, 5, 22; LIN full — `lin_full.check_file` пуст

G8 — каждый файл ≤ 300 строк; тесты других авторов не менялись.
CHECK: wc -l models_v2/gl3v/t4c8/rep*.py models_v2/gl3v/t4c8/run_full.py models_v2/gl3v/t4c8/reg_full.py tests/test_gl3v_t4c8_e_*.py
EXPECT: каждый ≤ 300
EVIDENCE: 73 / 140 / 114 / 143 / 230 / 51 / 172 / 191; контрольно 100 passed у чужих `t4c8_{a_anc2,c_reg,c_ladder,d_run,t_ladder_reg}` после регистрации full-пар

## Отступления
- ↺ к2 не входит в R1 (а)–(е) (как в C7): печатается рядом; у M22 p к2 = 0,100 (1 из 19), при строгом «p < 0,10» не пройден — записано в отчёте.
- ↺ Холм N = 72 — справочная колонка p_holm_72 по девяти ступеням R1; решение — по p = 0,10 без поправки ((70)); наименьший p_holm_72 = 0,251.
- ↺ Full-пары карточками не перечислены; регистрация — `reg_full.py` по образцу C7 (`T4C8H<h>.F.full`, scope full); в N dev (72) не входят.
- ↺ Сравнение full — «точные» версии (`final_rows.base_frames`, (98)), Холм m = 9 (3 h × 3 модели), без рекомендованных (в C7 было 18).
- ↺ P22 на dev хуже B0 на 3,26 % при ожидании ≈ M22; причина не расследована (код заморожен, (118)), записано в отчёте.
