# S-T-REG/RUN — регистрация пяти рядов, затем прогон и проверки W.G2, W.G4 — kodir, 12.11.2026 22:13 по date

Ориентир: ~25м · ≤ 2 процессов
Токены: порогов нет (Ж-244).
Блок владельца: Ж-262, Ж-263 (квитанции выданы: да, 21:29, 21:36)

## Цель
1. `models_v2/s18/t_reg.py` по `docs/otchety/harj_struct/S_T_SPEC.md` (коммит 4a1281c1) разд. 10 и **11.2**, по образцу `models_v2/s18/rd_reg.py` / `b10_reg.py` (читать, не менять): отказ до первой записи, если есть любой `data/regen/harj_struct/T/{rckt,rcktp,rckts,rckt0,rcdt}.parquet`, id уже есть в реестре, ключ `S.T.registered` уже есть, нет ключа `S.T.C0`; append 5 строк в `docs/otchety/harj_x1/ALL_TRIALS.csv` (одна `registered_at` по часам машины); ключ `S.T.registered` в `docs/otchety/harj_x1/CHECKPOINT.json` **слиянием** (прочие ключи побайтно не меняются; формат: sort_keys, ensure_ascii=False, indent=1, без завершающего перевода строки) с полями разд. 10 (n, n_base, n_wide, n_wide_base, rows = 5, c0, prior_sha256, spec_sha256). Ожидание: C0 истинно (`S.T.C0`) ⇒ N = 863 + 5 = 868, N_wide = 3441; если другой лист зарегистрировался раньше — текущее + 5 / + 10, печатается.
2. `models_v2/s18/t_run.py`: `--run rckt|rcktp|rckts|rckt0|rcdt|all` вызывает `t_walk` (уже написан, не менять) только при `S.T.C0` истинном и наличии `S.T.registered`; пишет `T/{…}.parquet`.
3. Порядок: `t_reg --register` → `t_reg --check` (R.G1) → прогон всех пяти рядов → `python3 -W ignore -m models_v2.s18.t_walk --check-pit` (W.G2) и `--check` (W.G4) — EVIDENCE этих двух гейтов допиши в **свой** файл гейтов (не в `GATES_T_WALK.md`). Стоп-правило по времени — разд. 12.2 (ряд > 5 мин — стоп и доклад). Перед счётом — `df -h`.

## Владение
- `models_v2/s18/t_reg.py`, `models_v2/s18/t_run.py`
- append 5 строк в `docs/otchety/harj_x1/ALL_TRIALS.csv`; ключ `S.T.registered`
- `data/regen/harj_struct/T/{rckt,rcktp,rckts,rckt0,rcdt}.parquet`, `data/regen/harj_struct/T/_part/`
- `docs/otchety/harj_struct/GATES_T_REG.md`

## Гейты
`templates/GATES.md` → `GATES_T_REG.md`: R.G1 (разд. 11.2), RUN.G1 — пять parquet по 2198 строк, время каждого ряда; W.G2, W.G4 — CHECK/EXPECT разд. 11.3. R.G2 (pytest) закрывает дирижёр. Красный гейт — число и доклад, пороги не менять. W.G6 (б) — уже красный, классифицирован дирижёром как диагностика (журнал, 22:13); на твой лист не влияет.

## Обязательные правила
`.claude/rules/polnota.md`, `.claude/rules/orkestratsiya.md`, `.claude/rules/proverka.md`, `.claude/rules/mutations.md` (№ 30, 117, 145, 164, 174), `.claude/rules/dannye.md` (Д5).
Тесты пишет тестировщик, не ты; `tests/` не трогать. `import torch` первым, потоки torch = 1. `--check` только читают.
Реестр только дополняется: проверка по id, не по позиции; прежние строки побайтно (prior_sha256).
Блоки владельца принимаются только в main (Ж-115).
Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл, без `> log`; файлы — только Write/Edit.

## Запрещено
- правка существующих модулей (включая `t_data*`, `t_model`, `t_walk*`) и сохранённых рядов;
- чтение `.env`, `test_locked/`, опционных данных, RVI, `data/fwd/models/OPENED_HARJ_FWD*.json`;
- оценка QLIKE и любые сравнения рядов (это лист T-EVAL); запись вне владения.

## Формат отчёта
`templates/otchet_agenta.md`, ≤ 500 слов, реестр «закрыто N из M», CHECK-команды, время каждого ряда, доля месяцев с δ ≠ 0 по рядам (без QLIKE).

## Лимит процессов
≤ 2.
