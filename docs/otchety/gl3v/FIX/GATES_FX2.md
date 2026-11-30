# GATES_FX2 — Р7-FX2, дефекты № 230 (а)–(г)

Автор — kodir, 30.11.2026. Тесты не менялись; коммитов и `--write` нет.

| № | Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | (а) sha кода в отчётах C10 берётся из снимка `decision.json`, `--check` зелёный без `--write` | `python3 -W ignore -m models_v2.gl3v.t1c10.c10_report --check` | rc 0, «OK» | rc 0, «OK» (`c10_text.py`: `dec["code_sha"]`, `dec["card_sha"]`; в `decision.json` sha запуска 507e0bbc…) |
| G2 | (б) `select.accepted` не содержит контролей; `decision.json` не перезаписан | `pytest -q tests/test_gl3v_t1c10_*.py`; `git status --short docs/otchety/gl3v/T1/C10` | зелёные; пусто | 242 passed в сумме с t1s4/t1s5/t4c4 (минус 4 ожидаемых XPASS); git status по T1/C10 пуст |
| G3 | (в) `spec_of_series_id` знает `T1S5.h1.*`; неизвестный — `KeyError` | `pytest -q tests/test_gl3v_t1s4_roles.py tests/test_gl3v_fixv5b_cov101.py` | 3 XPASS (strict) | 3 XPASS(strict) |
| G4 | (г) `h1k.gate` читает FIX выпуска регистрации (`fixarch`) | `pytest -q tests/test_gl3v_t4c4_h1k.py` | 2 XPASS (strict) | 2 XPASS(strict) |
| G5 | `--check` затронутых модулей зелёные | `c10_report`, `t1s4.s4_report`, `t1s5.report`, `t4c4.h1krep`, `t4c4.rep` `--check` | rc 0 | все OK |
| G6 | Полный прогон `scripts/gl3v_check.sh` — красные только ожидаемые XPASS | см. команду | только XPASS strict | 5 ожидаемых XPASS; посторонние: `t2019_calc` teardown и `t1s7_spec::…not_repeat` (параллельная запись чужого листа в `REESTR.csv`; в одиночном прогоне зелёные); `cov.build --check` красный от чужого `VERIFY_STATUS_ITOG.csv` |
| G7 | Тесты не менялись, коммитов нет | `git status --short tests/` | пусто | пусто |
