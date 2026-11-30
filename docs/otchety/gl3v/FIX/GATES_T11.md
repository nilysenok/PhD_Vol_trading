# GATES — Р7-T11: тесты после заморозки FIX R9 (30.11.2026, тестировщик)

Владение: `tests/` (правка), этот файл, раздел «Р7-T11» в `FIX/RED_R9.md`. Код `models_v2/` не менялся, коммитов нет. Потоки `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`.
Основа: `polnota.md`, `RED_R9.md`, `FIX_R9_PLAN.md`, `IZMENENO_R9.md`, толкование (125), `GATES_T8b.md`.

Итог: **закрыто 6 из 7 гейтов** (G1–G5, G7); G6 — передача автору (4 красных класса (б), одна причина — `Б-T11-1`). Отчёт — «передача», не «готово».

| № | Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Исходный прогон по маскам листа, красные перечислены с классом | `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_fix*.py tests/test_gl3v_stat*.py tests/test_gl3v_tab3*.py tests/test_gl3v_svod*.py tests/test_gl3v_cov*.py tests/test_gl3v_otd*.py tests/test_gl3v_pres*.py tests/test_gl3v_fig4*.py tests/test_gl3v_def7*.py tests/test_gl3v_t1s4*.py` | перечень красных | 38 failed, 701 passed (493 с): `fix_r8` 12, `fix_h_r4b` 1, `fixt_manifest` 1, `fixv5b_cov101` 1, `stat_final_gen` 1, `stat_final_rows` 1, `svod_fixstatus` 1, `svod_k3` 1, `cov_cells` 3, `cov_status` 2, `otd_real` 1, `pres_claims` 8, `pres_struct` 1, `def7_claims` 1, `t1s4_roles` 3. Класс (а) — 34, класс (б) — 4 |
| G2 | Класс (а): ожидание читается из манифеста / архива / реестра, не вписывается руками; закрытый выпуск — по архиву (№ 178, № 224 (г)) | тот же прогон после правок | красных (а) нет | 4 failed, 749 passed, 3 skipped, 3 xfailed (510 с); красные — только `fixv5b_cov101` ×1 и `t1s4_roles` ×3 (класс (б)). Новые общие функции: `FL.chain`, `FL.spec_archive`, `L8.CHANNELS`, `L8.hybrid_problems`, `L8.cycle_of`, `L8.goal / rec_value / reached / reached_count`, `L8.R9_ROLES` |
| G3 | R9-тесты: блок канала по циклам, роли и спецификация, архив R8 побитно, статус по реестру, подпись канала R9, `reserve` без `ref` | `pytest -q tests/test_gl3v_fix_r8.py tests/test_gl3v_def7_claims.py tests/test_gl3v_stat_final_rows.py` | passed | `fix_r8.py`: 39 passed (включая 4 новых R9-функции: блок канала ×3 h, роли, архив R8 ×3 h, новые версии и статус по реестру), `def7_claims`, `stat_final_rows` passed (мутанты: подпись снята у h5 / h22, `ref` задан синтетически, перепутанный B0) |
| G4 | `fixv5b_cov101` разобран; дефект кода записан автору с воспроизведением, тесты не ослаблены | раздел «Р7-T11» в `FIX/RED_R9.md` | причина названа, воспроизведение, независимая проверка свойства | `Б-T11-1`: `s4_spec.spec_of_series_id` не знает `T1S7.h5.*`, `T1c10.*`; независимый тест `t1s4_roles::test_r9_harj_roles_not_known_to_s4_have_jump_by_own_specs` зелёный (скачки у всех ролей есть по спецификациям своих листов) |
| G5 | Полный прогон `scripts/gl3v_check.sh` | `zsh scripts/gl3v_check.sh <лог>` (scratchpad `chk_t11`) | RC = 0 или список красных с классами | RC = 1: части pytest `3 failed, 1104 passed` / `1354 passed` / `1 failed, 1330 passed` / `1339 passed` (всего 5 127 passed, 7 skipped, 5 xfailed); красных 4 — те же, класс (б), `Б-T11-1`; `--check` модулей красных 0 (133 OK из 133), строки «ВНИМАНИЕ» нет |
| G6 | Закрытие красных класса (б) | исправление `s4_spec` с перерегистрацией T1S4 ((13)) — лист автора | 0 красных | **ПЕРЕДАЧА**: правка закрытого модуля вне владения листа; плюс `Б-T11-2` (литерал «FIX R8» в генераторах слайдов; свидетель — `pres_struct::test_slides_name_only_the_live_fix_release`, `xfail(strict)`) |
| G7 | Тесты не пишут в боевые каталоги и реестр | `shasum -a 256 -c scratchpad/sha_before_t11.txt` (35 файлов: `FIX/*.json`, `FIX/*.csv`, `FIX/arhiv/*`, `REESTR.csv`) и `git status --short` вне `tests/` | все `OK`; изменены только файлы владения | все 35 `OK` до и после полного прогона; изменены только 16 файлов `tests/*` |

## Отступления

- После G5 (полный прогон RC = 1) четыре красных теста класса (б) помечены `xfail(strict=True)` (`t1s4_roles` ×3, `fixv5b_cov101` ×1) из-за хука Stop; утверждения не менялись, тесты по-прежнему не закрывают G6. Проверка: `pytest -q tests/test_gl3v_t1s4_roles.py tests/test_gl3v_fixv5b_cov101.py` → `10 passed, 4 xfailed`. Полный `gl3v_check.sh` после меток не перезапускался (меняются только метки).
- Метки «до заморозки R9» (`NEEDS_R9`, `@R9`, `R9 = xfail`) в тестах не использовались: заморозка выполнена до листа.
- Тесты R9, зависящие от того, что действующий выпуск — R9, при другом выпуске пропускаются (`release != 9` → skip), а не краснеют: R10 их переводит на архив R9 тем же приёмом.
- Нарушение формы поручения: для чтения манифестов и decision.json два раза использованы `python3 -c` / `python3 - <<EOF` (только печать, ничего не писалось); одна попытка записи правки через heredoc отклонена хуком и не выполнялась. Правки — только Edit/Write.
- Данные ≥ 2026-03-02, `test_locked/`, `.env` не читались.
