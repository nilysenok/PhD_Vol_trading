# Гейты В25-CHTENIE (создан 2026-12-07 16:29 по `date`, до первой правки кода; закрыты после прогона)

Снимок копии HAR-J до работы: sha256 вывода `GIT_OPTIONAL_LOCKS=0 git -C <harj> status --porcelain` = b83bf34947d59226b7fdedf9837d045cdd09bc5e17847cd5ac77b64b95618133.

| № | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | `m17(ряд, чтение, окно)` в `lgbm_nhc`, QLIKE и М17 — импорт `common` | `python3 -m pytest tests/test_gl3v_lgbm_nhc.py -q` | passed | 15 passed |
| G2 | чтение А full на воротах до 6 знаков | `python3 -m models_v2.gl3v.lgbm_nhc --check` | 0,360250 / 0,620229 / 0,863762 / 0,839556 | совпало, 4 строки «ок», rc 0 |
| G3 | HAR-J: А, Б full и тест 2019 из записки | тот же `--check` | 9 чисел записки | совпало, 9 строк «ок» (всего 13 «ок») |
| G4 | BYLO.csv и BYLO.md ≤ 60 знаков | `python3 -m models_v2.gl3v.lgbm_nhc` | файлы есть | 53 строки; ширина ≤ 59 |
| G5 | мутанты (выпала из А; Б не снимает) и граница дат (03.02 проходит; 04.02, 02.03 — отказ) | `pytest tests/test_gl3v_lgbm_nhc.py -q` | passed | 15 passed |
| G6 | охрана замыканий ворот | `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q` | 17 passed | 17 passed |
| G7 | копия HAR-J без изменений | `git -C <harj> status --porcelain \| sha256sum` | равно снимку | b83bf349…8133, равно |
