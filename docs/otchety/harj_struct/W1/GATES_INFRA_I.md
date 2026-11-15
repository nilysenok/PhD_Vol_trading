# GATES — роль I (W1), 15.11.2026 14:47 по date

Команды: `python3 -W ignore -m models_v2.s18.<модуль> ...` из корня проекта.

- G1 `w1_reg --dry-run A --demo`; EXPECT: rc 0, «6 отказов до записи … ok»; EVIDENCE: 14:46 rc 0, «боевые файлы не тронуты: True -> ok», N 887 / 3479 на копии.
- G2 `w1_reg --check A` (до регистрации); EXPECT: rc 1, «нет REG.json или CARD.md» (только чтение); EVIDENCE: rc 1, как ожидалось.
- G3 `w1_guard --snapshot`, затем `--compare`; EXPECT: rc 0, «охраняемые файлы не изменены»; EVIDENCE: 2872 файла, rc 0.
- G4 `w1_guard --team` на синтетическом модуле (scratchpad `w1/infra/try_guard.py`); EXPECT: 5 заложенных нарушений пойманы, 3 допустимые записи не помечены; EVIDENCE: 6 строк (импорт чужого, 2 записи вне путей + запись CHECKPOINT, литерал, roll), допустимые не помечены.
- G5 `w1_queue run --team A --threads 2 -- printenv OMP_NUM_THREADS`; EXPECT: «2», rc 0; EVIDENCE: «2», rc 0.
- G6 `w1_queue run --threads 4`; EXPECT: rc 3; EVIDENCE: rc 3. `--slots 1 --wait 2` при занятом слоте; EXPECT: rc 4; EVIDENCE: rc 4. Журнал: старт и конец записаны.
- G7 `W1_INFRA.md` (git status, stash, sha, ресурсы, почему не отдельные копии); EXPECT: файл есть, цифры из команд; EVIDENCE: файл записан 14:47.
- G8 Боевая регистрация не запускалась; EXPECT: ключей `S.W1.*` в CHECKPOINT нет; EVIDENCE: `--register Z` отказан, боевые файлы sha до/после совпали (G3).
- ABANDON: нет. Открыто: тесты инфраструктуры — отдельный проверяющий; `base_n` по плану статистика (❓).
