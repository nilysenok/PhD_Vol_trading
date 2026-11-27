# GJR_GATES_R2 — гейты листа Р2-M7 (27.11.2026, 14:1x)

Закрыто 9 из 9. Команды — из корня репозитория, `OMP_NUM_THREADS=1`, `python3 -W ignore -m`.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Заморозки хранят коммит, sha кода и sha рядов; прежние не перезаписаны | `pytest tests/test_gl3v_m7z_freeze.py::test_real_freeze_files_have_commit_code_sha_and_series tests/test_gl3v_m7z_freeze.py::test_write_never_overwrites_existing_freeze` | passed | passed; `GJR_FREEZE_R1.json`, `NN_FREEZE_R1.json`, `GJR_FREEZE_M7c.json` на месте; ряды в новой и прежней заморозке GJR (15) и NN (25) побитно те же |
| G2 | Комментарий в копии общего кода не краснит, подмена числа ряда краснит | `pytest tests/test_gl3v_m7z_freeze.py -k "comment or substituted"` | passed (GJR, дневной GJR, NN) | passed: комментарий в `common/m17.py`, `common/data.py`, `m7/spec.py` — rc 0 и строка «код изменён после заморозки: файлы …»; ряд ×1,001 — rc 1, «ряд … sha не совпал» и «не совпал с пересборкой из рядов» |
| G3 | `params_sha` карточки GJR совпал с реестром | `python3 -W ignore /…/scratchpad/cikly/k2_n2/regsha.py` и `pytest …::test_registered_params_sha_equals_current_for_every_id_and_h` | `{True}` у 4 id, 12 пар | `{True}` у `M7z.GJRS.dev/full/print.full/noirao.full`; тест passed (включая 6 пар `M7z.GJRD.*`) |
| G4 | Правка карточки после регистрации ловится `--check` | `pytest …::test_card_edit_after_registration_is_red_on_params_sha …::test_daily_card_edit_after_registration_is_red_on_params_sha` | passed | passed (rc 1, «params_sha реестра != текущему») |
| G5 | Дневной GJR зарегистрирован до счёта; ряды после регистрации | `grep M7z.GJRD docs/otchety/gl3v/REESTR.csv`; время файлов `M7-GJRD-*` | reg раньше рядов, 6 пар reg + 6 res | reg 14:00:18, ряды 14:00:24 (dev) и 14:00:26 (full), res 14:00:24–26 |
| G6 | Дневной GJR: PIT, известный ответ, мутации | `pytest tests/test_gl3v_m7z_gjrd.py` | passed | 9 passed (параметры шага не зависят от года шага; прогноз даты t не зависит от данных после t; мутанты «подгонка по году Y», «доходность t+1», «π^h вместо π^(h−1)» пойманы) |
| G7 | М17 / D1 и DM дневного GJR против основной и К0 (тест 2019, dev, full) | `gjr_daily --check` | OK, rc 0 | OK; `GJR_DAILY_REPORT.md`, `GJR_DAILY_ALL.csv`, `GJR_DAILY_DM.csv` |
| G8 | Н-2 раскрыта в `NN_CLOSE.md`, строка без пары-артефакта — диагностика; таблица по годам и бумагам | `nn_close --check`; `gjr_nn_years --check` | OK, rc 0 | OK; константа 0,7063 / 0,7091 / 0,6925 против 0,8958 / 0,8975 / 0,8788; таблица `GJR_NN_YEARS.md` через `m17.robust` |
| G9 | Проверки закрытых модулей зелёные, закрытые ряды не тронуты | `gjr_close --check`, `gjr_close --check-known`, `nn_close --check-known`, `m7.report --check`, `pytest tests/test_gl3v_m7*.py` | OK / OK / OK / OK / passed | OK ×4; 45 passed, 1 xfailed (прежний `test_gl3v_m7_sha_iso`, xfail strict) |

ABANDON: нет. Отступления и своя ошибка — в отчёте дирижёру.
