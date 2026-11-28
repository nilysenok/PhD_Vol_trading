# GATES — лист Р4-STAT (Ж-314, 28.11.2026)

Владение: `models_v2/gl3v/stat/*`, `docs/otchety/gl3v/STAT/*`, `tests/test_gl3v_stat_*.py`. Только сохранённые ряды, без обучения. Данные ≥ 2026 не читаются: фильтр года стоит при чтении ряда (parquet `filters`, ≤ 2025) и в `clip_frames`; тест «строка 2026 не проходит».

| Гейт | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Карточка STAT_CARD.md написана до кода и счёта, ровно по (42), (45) | `ls docs/otchety/gl3v/STAT/STAT_CARD.md` и `grep -ci "объявлено до счёта" docs/otchety/gl3v/STAT/STAT_CARD.md` | файл есть, строка найдена | закрыто: файл создан первым (до `models_v2/gl3v/stat/`), grep ≥ 1 (28.11) |
| G2 | Σ D_t равна разности М17 `common/m17` (≤ 1e-12) на синтетике и на реальной паре | `python3 -W ignore -m pytest -q tests/test_gl3v_stat_core.py` | passed | закрыто: 11 passed; реальные пары — 6e-17…7e-17 (`DM_STARY.md` §5) |
| G3 | iid-синтетика: размер DM-теста ≈ 5 %; MA(h−1): лаг (45) держит размер | `python3 -W ignore -m pytest -q tests/test_gl3v_stat_size.py` | passed | закрыто: 4 passed |
| G4 | Мутанты пойманы: лаг 0 при h = 22; бутстрап по бумагам; Холм с N = строки; ряд со сдвигом +1 день; строка 2026 | `python3 -W ignore -m pytest -q tests/test_gl3v_stat_mut.py` | passed | закрыто: 5 passed |
| G5 | Бутстрап: известный ответ, воспроизводимость по seed, нулевое p, не меньшая эффективность | `python3 -W ignore -m pytest -q tests/test_gl3v_stat_boot.py` | passed | закрыто: 10 passed (все 5 файлов вместе: 45 passed, 28,7 с) |
| G6 | `DM_STARY.md`: 13,55 / 0,16 / 7,03 воспроизведены; причина названа; `--check` зелёный | `python3 -W ignore -m models_v2.gl3v.stat.old_dm --check` | rc 0 | закрыто: «OK: DM_STARY.md совпадает с пересчётом», rc 0; тест `test_old_dm_reproduces_printed_values` |
| G7 | `NI_FIX.csv` по парам FIX; `--check` зелёный, ничего не пишет | `python3 -W ignore -m models_v2.gl3v.stat.ni_fix --check` | rc 0 | закрыто: rc 0; тест mtime не меняется |
| G8 | `SLOZHNOST.csv`: «нет файла модели» где нет | `python3 -W ignore -m models_v2.gl3v.stat.slozhnost --check` | rc 0 | закрыто: rc 0 |
| G9 | `DM_TEKUSHCHIE.csv`: 9 + 9 + 3 на окно, гибрид подписан по (47), `--check` не зависит от живого реестра | `python3 -W ignore -m models_v2.gl3v.stat.tekushchie --check` | rc 0 | закрыто: rc 0; тест с подменой `reestr.n_program` на исключение |
| G10 | Файлы ≤ 200 строк, функции ≤ 40; неизвестный флаг — rc 2 без записи | `python3 -W ignore -m pytest -q tests/test_gl3v_stat_gen.py` | passed | закрыто: 15 passed |
| G11 | Чужое не затронуто | `git status --short models_v2 tests docs/otchety/gl3v/STAT` | новые пути листа в `stat/`, `STAT/`, `tests/test_gl3v_stat_*`; изменённые `t4/c1_m10.py`, `t4c2/hrep.py` и `t1c6`, `t3c6`, `t4c2/*` — других листов | закрыто: мои правки только во владении; остальные пути в статусе — чужие листы (Р4-H1, Р4-T1C6, Р4-T3C6) |
