# GATES Л12-Т (тестировщик, 03.12.2026)

Владение: `tests/test_gl3v_r14h_k1u_arhiv.py` (156 строк), этот файл. Код пакета не менялся. Мутанты в процессе — плагин `/Users/nilysenok/.claude/jobs/fb9a18aa/tmp/L12T/mutplug.py` (`-p mutplug`, `L12T_MUT=…`; на диск боевого дерева ничего не пишет).

## G1 — реестр и `params_sha` на боевом дереве
CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_r14h_k1u_arhiv.py`
EXPECT: `reg.check() == []`; `params_sha()` = значение 36 строк `REESTR.csv` (csv-чтение в тесте), начало `f2de6fbe2caf`
EVIDENCE: `11 passed in 1.25s`

## G2 — мутация «живой FIX» / байт архива (tmp-копия дерева)
CHECK: тесты `test_honest_module_live_fix_changes_and_archive_byte`, `test_archive_byte_changes_params_sha_and_check_on_copy`
EXPECT: живые FIX изменены — `params_sha` и `check()` те же; байт `FIX_h1_9010324d.json` (и h5) — `check()` не пуст
EVIDENCE: passed (в составе 11 passed)

## G3 — мутанты кода (копии `reg.py` в tmp, загрузка по пути): `live_fix`, `no_fix_names`, `no_archive_input`
CHECK: `-k mutant`; сверх того — те же мутации в процессе боевого модуля
EXPECT: каждый ловится
EVIDENCE: `test_mutant_is_caught[3 вариантов]` и `test_mutant_live_fix_reads_live_on_battle_tree` passed (мутант ловится). В процессе: `L12T_MUT=live` → 5 failed (honest, inputs_are_archive, honest_module…, mutant[no_fix_names], untouched); `no_names` → 3 failed; `no_archive` → 7 failed

## G4 — `t4k1u` не читает живой FIX напрямую; сканер сам ловит мутантные строки
CHECK: `-k "no_module_reads or scanner"`; мутант `L12T_MUT=static` (в `data.py` копии добавлена строка с путём `FIX/FIX_h1.json`)
EXPECT: перечень прямых чтений пуст; мутант → красный
EVIDENCE: passed; мутант: `AssertionError: assert {'data.py': [43]} == {}`, 1 failed. Косвенные чтения (вне листа, не ограничиваются): `t4k1/inp.py` (`model_frames` → `stat.final_rows.base_frames`, «точные версии манифеста FIX»), `stat/final_rows.py` (манифесты FIX, блок `hybrid`) — через `data.py` и `rep.py`

## G5 — изоляция (№ 43/52/222 г/224 в/226 а)
CHECK: `-k untouched`; мутант `L12T_MUT=leak` (`MonkeyPatch.undo` не снимает подмены)
EXPECT: sha боевых FIX, архива, карточки, VERIFY, `REESTR.csv` до/после равны; `reg.ROOT`, `reg.code_sha` восстановлены
EVIDENCE: passed; мутант: `1 failed` (`test_run_untouched_and_patches_do_not_leak`)

## G6 — широкий набор
CHECK: `OMP_NUM_THREADS=2 python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_t4k1u_*.py tests/test_gl3v_r14*.py tests/test_gl3v_fig4*.py tests/test_gl3v_cov*.py tests/test_gl3v_t4fix_live.py`
EXPECT: 0 failed
EVIDENCE: `331 passed in 132.32s`

Закрыто 6 из 6. `git status`: из отслеживаемого/нового только `tests/test_gl3v_r14h_k1u_arhiv.py` и этот файл.
