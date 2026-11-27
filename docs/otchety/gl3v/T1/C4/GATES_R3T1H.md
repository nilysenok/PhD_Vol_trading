# GATES — лист Р3-T1H (HAR-J: ADD1, упрощение h5, цикл 4 h22), 27.11.2026

| № | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | карточки и спецификация записаны и зарегистрированы до счёта | время файлов `C3B_ADD1_CARD.md`, `SPEC_HARC_ADD1.md`, `C4_CARD.md`, `U5_CARD.md` 16:57; строки реестра 16:59 (`REESTR.csv`) | файлы раньше `reg` | `ls -l`: 16:57; `date` перед регистрацией 16:59:23; `c4_report --check`: порядок reg → res ок |
| G2 | сильный контроль ADD1 (h5, h22) посчитан проектным кодом и сверен с проверяющим | `python3 -W ignore -m models_v2.gl3v.t1c3b.ad_report --check` | `ок`; Δ RC против K6x0 +1,11 / +0,16; макс сдвигов +0,28 / +0,24 | `C3B_ADD1 --check: ок`; таблица сверки в `C3B_ADD1.md` разд. 1 |
| G3 | упрощение h5 по правилу (10), воспроизведение KAL | `python3 -W ignore -m models_v2.gl3v.t1c4.u5_report --check` | `ок`; разность с `KAL_FULL.csv` ≤ 1e-9 | `U5 --check: ок`; `u5_decision.json`: разности 0,0 |
| G4 | цикл 4 h22: три гипотезы, контроли, решение | `python3 -W ignore -m models_v2.gl3v.t1c4.c4_report --check` | `ок`; `decision.json`: selected = null | `C4 --check: ок` |
| G5 | закрытые отчёты T1 не покраснели от новых регистраций (№ 178/215) | `--check` t1.report, t1c2.c2_report, t1c3.c3_report, t1c3b.cb_report | все ок | все четыре ок |
| G6 | тесты и мутанты | `python3 -W ignore -m pytest tests/test_gl3v_t1c4_*.py -q`; `scratchpad/gl3v/R3T1H/mutate.py` | 29 passed; 12 мутантов из 12 пойманы | 29 passed; 12 из 12 пойманы |
| G7 | журнал запусков | `python3 -W ignore -m models_v2.gl3v.common.zapusk --check` | OK | OK |
| G8 | файлы ≤ 200 строк, py_compile | `wc -l`; `python3 -m py_compile` | ≤ 200; без ошибок | максимум 139; compiled |
