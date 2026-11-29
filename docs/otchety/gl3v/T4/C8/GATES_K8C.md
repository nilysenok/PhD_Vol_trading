# GATES_K8C — лист K8-3 (kodir, автор T4, цикл 8, 29.11.2026; правка кодера)

Запуск CHECK — из корня рабочей копии. Файлы: `models_v2/gl3v/t4c8/ladder.py`, `reg.py`; тесты `tests/test_gl3v_t4c8_c_{ladder,reg}.py`. Реестр: закрыто 6 из 6; ABANDON 0; pending 0. Счёт dev не выполнялся (лист K8-4).

G1 — перечень лестниц совпадает с карточками: h1 — 14, h5 — 11, h22 — 11 пар; id, роли, Г-пары.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_c_ladder.py
EXPECT: passed, 0 failed
EVIDENCE: passed (25 passed в одном прогоне двух файлов, G1 + G2)

G2 — dry-run ничего не пишет; повтор отказывает; отказ до записи при неверном PIN, незаявленной паре, после результата, без входов; N по своим строкам; `code_sha` по замыканию.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_c_reg.py
EXPECT: passed, 0 failed
EVIDENCE: 25 passed (оба файла)

G3 — `--dry-run` печатает 36 пар, все проверки (PIN, входы), реестр не меняется.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c8.reg --dry-run; grep -c T4C8 docs/otchety/gl3v/REESTR.csv
EXPECT: «пар: 36 {1: 14, 5: 11, 22: 11}», в реестре 0
EVIDENCE: пар 36 {1: 14, 5: 11, 22: 11}, code_sha 5290fc1dc503, params_sha 54d2ab069008; в реестре 0

G4 — `--write` дописывает 36 строк `reg` один раз, до счёта (результатов нет).
CHECK: python3 -W ignore -m models_v2.gl3v.t4c8.reg --write; grep -c "^reg,T4C8" docs/otchety/gl3v/REESTR.csv; grep -c "^res,T4C8" docs/otchety/gl3v/REESTR.csv
EXPECT: 36 строк reg (14 / 11 / 11 по h), res 0
EVIDENCE: 36 reg (h1 14, h5 11, h22 11), res 0

G5 — повторный `--write` отказывает, реестр не меняется.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c8.reg --write; grep -c "^reg,T4C8" docs/otchety/gl3v/REESTR.csv
EXPECT: RegistryError «уже зарегистрирована», 36
EVIDENCE: RegistryError «часть пар цикла 8 уже зарегистрирована…», 36

G6 — Г-пары `T4C8H{1,5,22}.G` с пометкой «диагностика, посчитано до регистрации (Р6-ARH8)» и путём `diag/d*.py`; входят в N.
CHECK: grep "^reg,T4C8H.*\.G," docs/otchety/gl3v/REESTR.csv
EXPECT: 3 строки с пометкой и путями
EVIDENCE: 3 строки (h1, h5, h22), пометка и пути скриптов присутствуют (h5: d1_mix, d2_chan, d3_h22)
