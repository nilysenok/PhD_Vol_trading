# GATES_INFRA — подключение волны W5 (команда P), 16.11.2026

Правка кода: одна — `models_v2/s18/w1_reg_w2.py:15`, в `WAVE_TEAMS` добавлено `"W5": "P"`. Запуск: `python3 -m …` из корня (`-I` не находит пакет `models_v2`: без PYTHONPATH он вне пути).
Временная копия плана и дерева: `scratchpad/w5/infra/root/` (не `docs/`). Реальной регистрации нет, `CHECKPOINT.json` / `ALL_TRIALS.csv` не тронуты.

G1 W2–W4 `w1_eval --check`
CHECK: `python3 -m models_v2.s18.w1_eval --wave W{2,3,4} --check`, вывод до и после правки — `cmp`
EXPECT: rc 0, вывод идентичен
EVIDENCE: rc 0 ×3, `cmp` — одинаково (`scratchpad/w5/infra/eval_W*.before.txt` / `.after.txt`)

G2 sha256 выходов W1–W4
CHECK: `find docs/otchety/harj_struct/W{1..4} data/regen/harj_struct/W{1..4} -type f | sort | xargs shasum -a 256` до / после, `cmp`
EXPECT: совпадают (2872 файла)
EVIDENCE: совпали

G3 тесты `tests/test_s18_w1_*.py tests/test_s18_w2_infra_*.py`
CHECK: `python3 -m pytest -q -p no:cacheprovider …`
EXPECT: до 571 passed, 13 xfailed; после то же
EVIDENCE: после 570 passed, 1 failed, 13 xfailed — упал `test_s18_w2_infra_mut.py::test_mutant_is_caught[Z4_table_w4_has_extra_team]`: якорь мутанта `'"W4": "O"}'` устарел (строка таблицы теперь кончается `"W5": "P"}`). Не поведение; чинит тестировщик. СТАТУС: ОТКРЫТ (тесты автор не меняет).

G4 guard W4 `--compare`
CHECK: `python3 -m models_v2.s18.w1_guard --wave W4 --compare`
EXPECT: rc 0
EVIDENCE: сразу после правки rc 1, единственное расхождение — `models_v2/s18/w1_reg_w2.py` (файл охраняется guard по префиксу `w1_`); после пересъёмки снимка W4 (копия прежнего — `scratchpad/w5/infra/guard_snapshot_w4.before_resnap.json`) rc 0. Снимки W2/W3 устарели ещё до правки (красные, не мои).

G5 W5 принимается регистратором (`--check`, `--dry-run --demo`) на временном плане
EVIDENCE: `--wave W5 P --check` читает `W5-N`, отказывает по отсутствию REG/CARD; `--dry-run --demo`: N 1017 / 3739, «10 отказов до записи … боевые файлы не тронуты: True -> ok», rc 0. Команда O в W5 — «команда 'O' ∉ P — регистрация отказана»; волна W6 — отказ.

G6 оценщик W5
EVIDENCE: `--wave W5 --self-test` на временном дереве: разбор плана 6 из 6, отказы входов 10 из 10, rc 0; `--check`: rc 0 («нет команд с таблицами»).

G7 guard W5
EVIDENCE: `--wave W5 --team O` отказ («команда ∉ P»), `--wave W4 --team P` отказ; `--wave W5 --team P` — «нет модулей wp_*.py (скан пуст)» (ожидаемо до кода); `--snapshot/--compare` W5 (файл в scratchpad) rc 0, охраняет каталоги W1–W4 и модули `w1_ wa_…wf_ wg_…wj_ wk_…wn_ wo_`.

G8 очередь W5
EVIDENCE: `queue_check.py`: (P, W5) → запуск rc 0; (O, W5), (P, W4), (P, W1), (X, W5) → rc 3. Прежняя неточность (не менялась): (A, W5) принимается, как и (A, W4).

G9 отказ W5 без плана (реальное дерево)
EVIDENCE: `w1_reg --wave W5 P --check` / `--dry-run`, `w1_eval --wave W5 --check` — «нет W5_STAT_PLAN.md … отказано», rc 1.

## Мутации для тестировщика
1. Z4: обновить якорь (`"W4": "O"}` → строка с W5) и добавить Z4b: `"W5": "P"` → `"W5": "PQ"` ловится `test_wave_cfg_and_table`-аналогом для W5 (`WAVE_TEAMS["W5"] == "P"`, `wave_cfg("W5")`, `PREV["W5"] == "S.W4."`, `"P" in LATER_TEAMS`).
2. База W5 — ключи `S.W4.*`: мутации «база = N волны W3», «чужой ключ выше базы допущен» (как для W4).
3. `W5-N` без поля / `rmax > res` / нет плана — отказ; Σ rows `S.W5.*` > res — отказ.
4. Guard: охраняется `wo_` (не `wp_`) в снимке W5; `w<x>_`-фильтр команды P не пропускает импорт `wp_` другой команды; мутация `<` → `<=` в `_earlier`.
5. Очередь: `(P, W4)` принято; `(O, W5)` принято.
6. Синтетический ключ базы в `w1_reg_dry._fresh` задан списком `("W3","W4")` — для W5 не нужен, пока в боевом `CHECKPOINT.json` есть `S.W4.*`; мутация (мной не проверена): убрать ключи W4 из копии — ожидается отказ базы «нет ключей S.W4.*».
7. План не пишется мной: проверить `W5-SAVED`-имена ≠ контролям/командам, srck=ref/family.
