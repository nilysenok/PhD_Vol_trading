# S-IV-EVAL — оценка пилота IV на D_M — kodir, 13.11.2026 02:58 по date (файл создан после запуска агента — см. журнал)

Ориентир: ~30м · ≤ 2 процессов. Блок владельца: Ж-266, Ж-267 (квитанции выданы: да).

## Цель
Лист **IV-EVAL** по `docs/otchety/harj_struct/S_IV_SPEC.md` (коммит b82eac98) разд. 7 и 11, гейты E.G1–E.G2 в `GATES_IV.md`: модули `models_v2/s18/iv_eval.py`, `iv_eval_chk.py` (при лимите 200 строк — `iv_eval_*.py`, перечислить); таблицы `docs/otchety/harj_struct/S_IV_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv`; ключ `S.IV.eval` в CHECKPOINT (слиянием; формат sort_keys, ensure_ascii=False, indent=1, без перевода строки в конце) — **до** любой таблицы с p. Образцы — `t_eval*.py`, `rd_eval*.py`, `b10_eval*.py` (читать, не менять); статистика — `a_eval_stat`, `a_eval_spa` без правок; QLIKE — `v4_ntp_state.qlike`.
- **Префикс выходов S_IV_ — проверить, что файлы с такими именами не существуют до записи** (класс № 182 а); если существуют и не ваши — стоп и доклад.
- Запуск на реальных рядах — только когда есть все пять `data/regen/harj_struct/IV/*.parquet`, ключ `S.IV.registered` и `python3 -W ignore -m models_v2.s18.iv_reg --check` проходит. До этого — код и проверка механики на синтетике.
- Первая таблица (разд. 7.6): абсолютные QLIKE S-IV, S-IVC, S-IVL, S-IVP, S-IVF, S-RCK, S-RCD, X1, W5-G, K1, K2, K3; первая и последняя t⁺, n; Δ к S-RCK, S-IVC, S-IVP с 90 % интервалами; Δ к W5-G, X1, S-RCD, K1, K2, K3. Затем добавочный эффект, годы (Σ = Δ), половины, 2026 до 27.02 и F, без 2022-02-24, без влиятельного дня, Δ_trim, неопределённость; диагностика разд. 7.5 и 7.6.
- Холм — N из `S.IV.registered` (класс № 178), m = 10; формулировки разд. 7.4; IV-DEC — разд. 7.5 кодом; защита разд. 7.2 с порогами без изменений; мощность — «разработочный результат».
- `--check` пересчитывает и сверяет таблицы побайтно, проверяет правило формулировок (вердикт против Δ и p — № 182 б), sha таблиц против ключа, только чтение.

## Владение
`models_v2/s18/iv_eval*.py`; `docs/otchety/harj_struct/S_IV_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC}.csv`, `GATES_IV_EVAL.md`; ключ `S.IV.eval`.

## Правила
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `mutations.md` (№ 103, 123, 125, 160, 175, 177, 178, 182), `otbor_statistika.md`. Тесты пишет тестировщик; `tests/` не трогать. Числа — только из расчёта. Блоки владельца — только в main (Ж-115). Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл, без `sed -i`, без `> log`; файлы — только Write/Edit.

## Запрещено
Правка существующих модулей и рядов (в т. ч. `IV/*.parquet`); чтение `.env`, `test_locked/`, опционных данных, RVI; запись вне владения.

## Отчёт
≤ 400 слов: первой строкой IV-DEC и Δ S-IV к S-RCK, к S-IVC, к S-IVP с интервалами; «закрыто N из M»; CHECK-команды.
