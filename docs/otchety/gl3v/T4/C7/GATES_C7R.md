# GATES — Р5-C7R: счёт цикла 7 (K7-11…K7-13), 29.11.2026

Листы K7-11 (`run`, `perm`), K7-12 (`rep` → `C7_DEV.md`), K7-13 (`run_full`, `rep_full`, `rep_cmp` → `C7_FULL.md`, `C7_CMP.md`) и дефект Д1 тестировщика (`walk`). Команды — из корня репозитория.
Автор: kodir. Тесты автора — `tests/test_gl3v_t4c7_r_*.py` (помощник `tests/t4c7_r_synth.py`); тесты авторов A–E и тестировщика не менялись.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Д1: эмбарго по умолчанию из данных; явное значение (в т. ч. 0) не меняется; тест тестировщика `test_t05_…[5]`, `[22]` — XPASS | `python3 -W ignore -m pytest tests/test_gl3v_t4c7_r_walk.py tests/test_gl3v_t4c7_t_walk_pit.py -q` | r_walk passed; два XPASS(strict) (pytest показывает их как FAILED до снятия метки тестировщиком) | 29.11: r_walk 8 passed; `t_walk_pit` t05[5], t05[22] — FAILED из-за XPASS(strict), остальное passed |
| G2 | подача контролей, единица h, CLI | `python3 -W ignore -m pytest tests/test_gl3v_t4c7_r_perm.py tests/test_gl3v_t4c7_r_unit.py tests/test_gl3v_t4c7_r_run.py -q` | passed | 33 passed (11 + 11 + 11) |
| G3 | регистрация 47 пар до первого результата | `python3 -W ignore -m models_v2.gl3v.t4c7.reg --write`; `grep -c "^reg,T4C7" docs/otchety/gl3v/REESTR.csv` | 47 reg, затем res | 47 reg записаны (до счёта); после full-регистрации 48 |
| G4 | счёт dev h1, h5, h22; единицы; результаты в реестре | `python3 -W ignore -m models_v2.gl3v.t4c7.run gate <h>`; файлы `T4C7H<h>.unit_h<h>_O.pkl` | ворота ок; 3 файла | ворота ок на h1, h5, h22 после счёта (sha не менялись); 3 pkl; задачи `T4C7-h{1,5,22}-dev2` — ok (первые запуски `*-dev` — fail по моей ошибке `--out`, раскрыто) |
| G5 | `C7_DEV.md` и таблицы; `--check` читает только | `python3 -W ignore -m models_v2.gl3v.t4c7.rep --check dev` | ok | «ok (только проверка)» |
| G6 | full только для принятых; `C7_FULL.md`; `C7_CMP.md` | `python3 -W ignore -m models_v2.gl3v.t4c7.rep --check full`; `… --check cmp` | ok | оба «ok (только проверка)»; full посчитан только для h5 (ANC) |
| G7 | `FIX_PREDLOZHENIE.md` — если принято | файл | при принятии | **не создан**: на h5 ступень ANC принята на dev, но на full F хуже B0 (+0,99 %, p DM 0,79), цель 0,600 не достигнута; h1, h22 не принято. Предлагать FIX нечего |
| G8 | размеры (≤ 200 строк), соседние тесты C7 | `python3 -W ignore -m pytest tests/test_gl3v_t4c7_*.py -q` | passed | 291 passed, 2 «failed» = те же XPASS(strict) t05; файлы ≤ 200 строк; длину функций автоматом не проверял |
| G9 | тесты не пишут в боевой реестр | `grep -c "^res,T4C7" docs/otchety/gl3v/REESTR.csv` | = результаты прогонов | 27 res (h1+h5+h22 dev = 26 + 1 full) — числа сходятся с прогонами |
