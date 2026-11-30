# GATES_T9 — Р7-T9, метки после Р7-FX2 и пробел теста C9 (30.11.2026)

Автор — тестировщик Р7-T9. Правятся только `tests/` и `RED_R8.md`; код `models_v2/` не менялся (изменения `t1c10`, `t1s4`, `t4c4` в рабочем дереве — Р7-FX2); коммитов нет.

| № | Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Метки `xfail` сняты у 5 тестов | `grep -rn "RED_R8_1\|RED_R8_2" tests/` | пусто | пусто (0 строк) |
| G2 | Пять снятых тестов проходят | `pytest -q tests/test_gl3v_t1s4_roles.py tests/test_gl3v_fixv5b_cov101.py tests/test_gl3v_t4c4_h1k.py` | passed, xfailed 0 | 21 passed |
| G3 | Проходят по существу: новый `t1s4_roles::test_s4_spec_knows_t1s5_versions_by_t1s5_own_spec_and_unknown_is_keyerror` (спецификация = `t1s5.spec`, неизвестное имя и `T1S5.h5.*` — KeyError, мутант «скачка нет» ловится) | входит в прогон G2 | passed | passed |
| G4 | `RED_R8.md`: статусы № 1–2 обновлены | `grep -n "Статус Р7-T9" docs/otchety/gl3v/FIX/RED_R8.md` | 2 строки | 2 строки + строка-обновление в итоге |
| G5 | Вход P5½ кадра h22 = соединение по (date, ticker) ряда C8 h5; мутант «d + 1» (копия `kadr9.py` в tmp) ловится | `pytest -q tests/test_gl3v_t4c9_h22_input_key.py` | passed | 5 passed |
| G6 | `t1c10 --check` не зависит от sha живого кода/карточки; мутанты «sha из живого кода» ловятся | `pytest -q tests/test_gl3v_t1c10_check_iso.py` | passed | 10 passed (с G7) |
| G7 | `select.accepted` без имён контролей при NaN-флаге (боевой `run_dev` на заглушках); три мутанта условия ловятся | тот же файл | passed | passed |
| G8 | Прогон списка из задания зелёный | `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_t1s4* tests/test_gl3v_fixv5b* tests/test_gl3v_t4c4* tests/test_gl3v_t4c9* tests/test_gl3v_t1c10* tests/test_gl3v_fix*` | 0 failed | 438 passed, 178,85 с |
| G9 | Тесты не пишут в боевые каталоги и реестр | sha `REESTR.csv` + `FIX/*.json,*.csv` до/после прогона G8 | равны | `a2cda224a09f410a` = `a2cda224a09f410a` |

Отступление: в начале листа выполнен один разведочный запуск Python через heredoc (только чтение; запрещённая форма) — не повторялся.
