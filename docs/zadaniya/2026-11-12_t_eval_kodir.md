# S-T-EVAL — оценка пяти рядов N1.6 на D_M — kodir, 12.11.2026 22:15 по date

Ориентир: ~30м · ≤ 2 процессов
Токены: порогов нет (Ж-244).
Блок владельца: Ж-262, Ж-263 (квитанции выданы: да, 21:29, 21:36)

## Цель
Модули `models_v2/s18/t_eval.py`, `t_eval_chk.py` (при лимите 200 строк — дополнительные `t_eval_*.py`, перечислить в отчёте) по `docs/otchety/harj_struct/S_T_SPEC.md` (коммит 4a1281c1) разд. 9 и **11.4**: таблицы `docs/otchety/harj_struct/S_T_{TABLE,STATS,GUARD,CONC,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv`, ключ `S.T.eval` в CHECKPOINT (слиянием ключей; формат sort_keys, ensure_ascii=False, indent=1, без завершающего перевода строки) — **до** любой таблицы с p.
Образцы — `rd_eval*.py`, `b10_eval*.py` (читать, не менять); статистика — `a_eval_stat`, `a_eval_spa` без правок; QLIKE — `v4_ntp_state.qlike`.

## Порядок
- Пять рядов `data/regen/harj_struct/T/{rckt,rcktp,rckts,rckt0,rcdt}.parquet` пишет параллельно лист T-REG/RUN после регистрации (ключ `S.T.registered`). Пока их нет — пиши код; на синтетике/малом наборе проверяй только механику без реальных рядов T. Запуск на реальных рядах — когда есть все пять файлов **и** ключ `S.T.registered`, а `t_reg --check` проходит. Если к концу файлов нет — доложи, E.G1 `pending`.
- Первая таблица — разд. 9.6: X1 / W5-G / S-RCK / S-RCD / S-RCKT / А1 / А1b / А2 / А3 / K2 / K3 (+ справочно K1, B_mix, S-RCKZ, S-RL1) с абсолютным QLIKE, датами, n, Δ и 90 % интервалами. Пути сохранённых рядов сравнения — как в `b10_eval_cfg.py` / `rd_eval_cfg.py`.
- Холм — N из ключа `S.T.registered` (класс № 178), m = 7. Формулировки — разд. 9.4; T-DEC — разд. 9.5, выводится кодом. Диагностика разд. 9.5 (последний абзац) и 9.6.
- В таблице DEC и в PARAMS — отметка «W.G6 (б) красный — диагностика: δ̂ не восстанавливаются на синтетике; вклад читается контрастами F» рядом с параметрами.

## Владение
- `models_v2/s18/t_eval*.py`
- `docs/otchety/harj_struct/S_T_{TABLE,STATS,GUARD,CONC,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv`, `docs/otchety/harj_struct/GATES_T_EVAL.md`
- ключ `S.T.eval`

## Гейты
`templates/GATES.md` → `GATES_T_EVAL.md`: E.G1 — CHECK/EXPECT разд. 11.4. E.G2 (pytest) закрывает дирижёр.

## Обязательные правила
`.claude/rules/polnota.md`, `.claude/rules/orkestratsiya.md`, `.claude/rules/proverka.md`, `.claude/rules/mutations.md` (№ 103, 123, 125, 160, 175, 177, 178), `.claude/rules/otbor_statistika.md`.
Тесты пишет тестировщик; `tests/` не трогать. `--check` только читает (sha256 выходов до и после). Числа в таблицах — только из расчёта, без ручного ввода.
Блоки владельца принимаются только в main (Ж-115).
Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл, без `> log`; файлы — только Write/Edit.

## Запрещено
- правка существующих модулей и сохранённых рядов (в т. ч. `T/*.parquet`);
- чтение `.env`, `test_locked/`, опционных данных, RVI, `data/fwd/models/OPENED_HARJ_FWD*.json`;
- запись вне владения.

## Формат отчёта
`templates/otchet_agenta.md`, ≤ 500 слов: первой строкой T-DEC и Δ S-RCKT к S-RCK и к А1 с интервалами; реестр «закрыто N из M»; CHECK-команды.

## Лимит процессов
≤ 2.
