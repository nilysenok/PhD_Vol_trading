# GATES_V5b — лист Р5-FIXV2 (волна 5i), 28.11.2026

Команды — из корня, `python3 -W ignore -m models_v2.gl3v.<модуль>`. Коммит не делается.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Таблица `RED_5h_RAZBOR.md`: каждый из 29 красных — тест, причина, класс | чтение файла | 29 строк + 1 новая | есть (30 строк) |
| G2 | (б) `t2019` читает `files_by_window` | `pytest tests/test_gl3v_fixv5b_t2019.py` | 3 passed; падали до правки | 3 passed (до правки 3 failed) |
| G3 | (б) таблица сложности без дубля версий S2 | `pytest tests/test_gl3v_fixv5b_slozh2.py`; `stat.slozhnost2 --write`, `--check` | passed; 31 строка | 3 passed (до правки 2 failed); OK |
| G4 | (в) `t2ust --check` по копии NI_FIX в снимке | `pytest tests/test_gl3v_fixv5b_t2ust.py`; `t2ust.build --check` | passed, rc 0 | 3 passed (до правки 3 failed); rc 0 |
| G5 | (101): пометка «HAR-RV, заменяется (101)» у HAR-J h1, h5 в COVERAGE | `pytest tests/test_gl3v_fixv5b_cov101.py`; `cov.build --write`, `--check`, `--check-known` | passed, rc 0 | 2 passed (до правки 1 failed); rc 0 |
| G6 | Цепочка и закрытые снимки | `--check`: svod, svod `--check-known`, pres, cov, cov `--check-known`, fig4, tab3, t2019, t2ust, t4c2.rep, t4c3.rep, stat.{tekushchie,final,ni_fix,slozhnost,slozhnost2}, t2s2/t3s2.report dev/full, `common.fix_h --check h` (1, 5, 22) | rc 0 | rc 0 ×все |
| G7 | Красные по маскам — только класс (а) | `pytest -q tests/test_gl3v_{fix_h_r4b,t2019,t2ust,stat,tab3,svod,pres,cov,fig4,t4fix,fixv5b_}*.py` | остаток — только (а) | 23 красных: (а) 13, (г) 10 — **не выполнено полностью**: класс (г) (id T2019; повторная проверка 3.x) не (а); список в RAZBOR |
