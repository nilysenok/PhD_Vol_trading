# Задание: пилот GT — исправить три дефекта, найденные тестировщиком, до фиксации (Ж-295, уточнение 23:34)

Роль: `kodir`, автор реализации (тесты не меняешь). Время — по `date`. Обязателен `.claude/rules/polnota.md`. Процедура GT, сигнал, η, α, миры, пороги, знаменатели, число повторов, правила решения — **не меняются** (уточнение владельца `docs/zadaniya/2026-11-18_harj_gt_utochnenie.md`). Правки хирургические, только эти три места.

## Дефекты (воспроизведены тестами `xfail(strict=True)`)
1. `models_v2/s18/wgt_core.py`, `pass_`: нет отказа при неконечных `a0`/`a1` (NaN в α даёт π = NaN; `CARD.md` разд. 2.4 требует отказ). Тест: `tests/test_s18_wgt_core.py::test_finite_nan_alpha_is_refused`.
2. `models_v2/s18/wgt_chk.py`, `admit`: сравнение снимков «до/после» только по ключам «до» — новый файл в каталоге GT не снимает `read_only`. Сравнивать полные словари (ключи и значения); снимок «до» и список отличий сохранять в `ADMIT.json` поимённо. Тест: `tests/test_s18_wgt_chk.py::test_admit_notices_new_file_created_in_gt_directory`.
3. `models_v2/s18/wgt_run.py`, `check`: при n файла ≠ n `rck` — `ValueError` вместо отчёта «n = … ≠ 2198». Тест: `tests/test_s18_wgt_run.py::test_check_reports_wrong_n_instead_of_crashing`.

## Проверка
- `OMP_NUM_THREADS=2 python3 -m pytest -q -p no:cacheprovider tests/test_s18_wgt_core.py tests/test_s18_wgt_pit.py tests/test_s18_wgt_syn.py tests/test_s18_wgt_chk.py tests/test_s18_wgt_run.py` — ожидается: три теста выше станут XPASS(strict) = failed (это ожидаемо — их переведёт тестировщик), остальные passed. Записать вывод.
- `python3 -W ignore -m models_v2.s18.wgt_chk --pre` — все ok; `--lock-test` — ok.
- Строку `↺` в `GT/CARD.md` разд. 11 (что исправлено, причина, откат) и EVIDENCE в `GT/GATES.md`; `REG.json` `card_sha256` — пересчитать, если CARD изменился.

## Владение
`models_v2/s18/wgt_core.py`, `wgt_chk.py`, `wgt_run.py` (только эти три места); `docs/otchety/harj_struct/GT/{CARD.md (разд. 11), GATES.md (EVIDENCE), REG.json (card_sha256)}`; scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/gt/fix/`.

## Запрещено
Тесты; `--admit`, `--freeze`, `--tune` боевые; seeds 93600–93999; реальная RV для «g»; прочий код; CHECKPOINT, ALL_TRIALS, журнал, STATUS.md, `.claude/rules/*`; `.env`; `test_locked/`. Команды: без `python3 -c`, `2>&1`, `2>/dev/null`, `/dev/null`, heredoc, `printf`/`cat >`/`echo >`/`sed -i`, `>`/`>>` в файлы проекта; файлы — только Write/Edit; без `git add/commit`.

## Отчёт
≤ 300 слов: сделано / проверено (вывод) / отступления.
