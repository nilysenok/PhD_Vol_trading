# S-IV-REG/RUN — регистрация пяти рядов, затем прогон — kodir, 13.11.2026 02:57 по date

Ориентир: ~25м · ≤ 2 процессов. Блок владельца: Ж-266, Ж-267 (квитанции выданы: да).

## Цель
Лист **IV-REG/RUN** по `docs/otchety/harj_struct/S_IV_SPEC.md` (коммит b82eac98) разд. 10, 11 и гейты R.G1–R.G4 в `GATES_IV.md`:
1. `models_v2/s18/iv_reg.py` — по образцу `rd_reg.py` / `t_reg.py` (читать, не менять): отказ до первой записи, если есть любой `data/regen/harj_struct/IV/{iv,ivc,ivl,ivp,ivf}.parquet`, id уже есть в реестре, ключ `S.IV.registered` уже есть, нет ключа `S.IV.SYN`; append 5 строк разд. 10 в `docs/otchety/harj_x1/ALL_TRIALS.csv` одной `registered_at` (по часам машины); ключ `S.IV.registered` **слиянием** (формат sort_keys, ensure_ascii=False, indent=1, без перевода строки в конце; прочие ключи побайтно) с полями n, n_base, n_wide, n_wide_base, rows = 5, syn, prior_sha256, spec_sha256. Допуск `S.IV.SYN` пройден ⇒ N = n_base + 5 (ожидание 873), N_wide = + 10 (3451); n_base — максимум по `S.*.registered` на момент регистрации (печатается). `--check` — по id, не по позиции.
2. `models_v2/s18/iv_run.py` — `--run iv|ivc|ivl|ivp|ivf|all`: только при пройденном `S.IV.SYN` и наличии `S.IV.registered` и проходящем `iv_reg --check`; вызывает `iv_walk.walk` (не менять) на `iv_data.phi_iv()` и `iv_data.y_f0()` (здесь RV t⁺ читается впервые — после регистрации); пишет `IV/*.parquet` с колонками разд. 11 + d, t_plus, rv, F0, F. Стоп: ряд > 5 мин.
3. Порядок: `df -h` → `iv_reg --register` → `iv_reg --check` → `iv_run --run all` → проверки выпуска из `GATES_IV.md` (R.G3/R.G4: 2198 строк, d/t_plus/rv = `rck.parquet` побитно, до включения F = F0 побитно, λ* = 0 ⇒ IV = IVC в днях месяца, u > 0, guard, min u) — CLI-проверка боевым путём, только чтение.
QLIKE и сравнения рядов не считать (лист IV-EVAL).

## Владение
`models_v2/s18/iv_reg.py`, `iv_run.py` (+ `iv_run_chk.py` при необходимости); append 5 строк в `ALL_TRIALS.csv`; ключ `S.IV.registered`; `data/regen/harj_struct/IV/`; `docs/otchety/harj_struct/GATES_IV_REG.md`.

## Правила
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `mutations.md` (№ 30, 117, 145, 164, 174). Тесты пишет тестировщик; `tests/` не трогать. Модули `iv_data`, `iv_model`, `iv_walk`, `iv_syn` не менять. Реестр только дополняется. Блоки владельца — только в main (Ж-115). Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл, без `sed -i`, без `> log`; файлы — только Write/Edit.

## Отчёт
≤ 400 слов: registered_at, N, время рядов, доля месяцев с θ ≠ 0 по рядам, guard, min u (без QLIKE); «закрыто N из M»; CHECK-команды.
