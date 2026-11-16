# GATES — W2 команда J (метаобучение правила обновления), исследователь-разработчик, 16.11.2026 02:39 по `date`

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2/j`. До «зарегистрировано» — потерь, QLIKE, λ, G на реальных целях t⁺ D_M нет; в `data/regen/harj_struct/W2/J/` ничего не пишется. Реальная RV использовалась только во вложении G7 (воспроизведение сохранённого `rck.parquet`).

## Стадия А — карточка и манифест

## G1 — карточка записана, ≤ 2 страниц (≤ 130 строк)
CHECK: `wc -l docs/otchety/harj_struct/W2/J/CARD.md`
EXPECT: ≤ 130
EVIDENCE: `51 docs/otchety/harj_struct/W2/J/CARD.md` (02:42, после правки разд. 3 и 6)

## G2 — манифест: JSON, team J, роли по `W2_STAT_PLAN.md` разд. 2 (одна main с `refit` = S-RCK, одна своя abl, без архивной abl)
CHECK: `python3 <sp>/reg_chk.py <корень>`
EXPECT: `team J; rows 4; roles main,abl,ctrl,ctrl` / `sha ok` / `ok`, rc 0
EVIDENCE: `team J; rows 4; roles main,abl,ctrl,ctrl` / `sha ok` / `ok`, rc 0 (02:42)

## G3 — `card_sha256` = sha256 `CARD.md`
CHECK: тот же `reg_chk.py`
EXPECT: `sha ok`
EVIDENCE: `sha ok`, sha256 `ba443d671c9eb8113095fb22195ae53929cfb0515d0d6536ed2bc99f896e285b` (02:42; прежняя 34e8c697… до правки 02:42 — заменена в манифесте, регистрации ещё не было)
**Повтор 02:57 по плану v2** (сообщение координатора: у abl нет `kind`; в v2 абляция J — фиксированное правило): abl → W2-J1b (`kind` = `off`, `part` = `mod`), W2-J1a → `ctrl` (`kind` = `off`); карточка разд. 4–5 и шапка исправлены. `reg_chk.py`: `team J; rows 4; roles main,abl,ctrl,ctrl` / `sha ok` / `ok`, rc 0, sha256 `bdec6bbddb72c50f69f9a73083bebe2ad3ed3088528fc0cafd0fcccb9c7c4d97`; `w1_reg --wave W2 --dry-run J`: `N 981, N_wide 3667; строк 4` / `10 отказов до записи … боевые файлы не тронуты: True -> ok`, rc 0.

## G4 — адресная проверка новизны: в карточке пути TA, Б10, X1/NTP/W3, V4 E5/RQC, V5 GS, X3, R, W1-C
CHECK: `grep -c "ta_core.py\|b10_layers.py\|de_e1_state.py\|v4_ntp_state.py\|x1_w3_core.py\|v4_e_kalman.py\|v4_rqc_r3.py\|v5_gs_core.py\|de_e3_core.py\|r_walk.py\|wc_walk.py" docs/otchety/harj_struct/W2/J/CARD.md`
EXPECT: ≥ 6 (строк с путями)
EVIDENCE: `6` (02:42)

## G5 — до регистрации нет выходов команды J
CHECK: `ls data/regen/harj_struct/W2/J`
EXPECT: каталога нет или пуст
EVIDENCE: `ls: data/regen/harj_struct/W2/J: No such file or directory` (02:42, после всех проверок стадии В)

## Стадия В — реализация и проверки до счёта (`models_v2/s18/wj_walk.py`, `wj_chk.py`)

## G6 — входы: даты D_M (sha пакета), rck совпадает по d, t⁺; θ̂ постоянна внутри месяца; m₀ = 2020-08-03; 106 месяцев; 75 активных, 16 с θ = 0; x0 побитно
CHECK: `python3 -W ignore -m models_v2.s18.wj_chk --inputs`
EXPECT: `inputs: ok`, rc 0
EVIDENCE: `inputs: m₀ 2020-08-03, месяцев 106, активных 75` / `inputs: ok`, rc 0 (02:41, в составе `--all`)

## G7 — вложение: k = (1, 1) ⇒ C, F_fr = rck побитно; слои над ним ⇒ F, X1_R, π = rck побитно; J1 при k_m ≡ (1, 1) = rck.F побитно; J1a в месяце m₀ = rck.C побитно
CHECK: `python3 -W ignore -m models_v2.s18.wj_chk --nest`
EXPECT: `nest: ok`, rc 0
EVIDENCE: `nest: ok`, rc 0 (02:41, в составе `--all`)

## G8 — PIT на реальном пути с синтетической целью: порча цели t⁺ > D не меняет k, допуск и выпуск месяцев ≤ D; мутация «закрыто + 1» в пуле меняет решение
CHECK: `python3 -W ignore -m models_v2.s18.wj_chk --pit`
EXPECT: `pit: ok` (честный путь — побитно; мутация поймана), rc 0
EVIDENCE: `pit: честный путь ≤ 2024-06-03 — побитно; мутация «закрыто + 1» — поймана` / `pit: ok`, rc 0 (02:41; первый запуск 02:40 упал IndexError на пустом пуле в подмене-мутанте — исправлен код проверки, не правила)

## G9 — известный ответ (синтетика F^fr(k*)·Z): при σ = 0,01 и k* = (0, ½) обучение даёт k* в ≥ 90 % включённых месяцев; при k* = (1, 1), σ = 0,5 доля месяцев с k ≠ (1, 1) у J1 ≤ 50 %
CHECK: `python3 -W ignore -m models_v2.s18.wj_chk --known`
EXPECT: `known: ok`, rc 0; доли печатаются
EVIDENCE: `known: k* = (0, ½), σ 0,01 — k̂ = k* в 1.000 включённых месяцев (n 50); k* = (1, 1), σ 0,5 — k ≠ (1, 1) в 0.320 (n 50)` / `known: ok`, rc 0 (02:41)

## G10 — прогнозы четырёх рядов на синтетической цели конечны и > 0; d, t⁺ = rck; первый включённый месяц правила печатается
CHECK: `python3 -W ignore -m models_v2.s18.wj_chk --fin`
EXPECT: `fin: ok`, rc 0
EVIDENCE: `fin: правило включается с 2022-10-03; включённых дат 1044` / `fin: ok`, rc 0 (02:41)

## G11 — `--run` до регистрации отказывает до записи; проверки только читают (sha ключей, реестра, rck до и после; каталог выходов не создан)
CHECK: `python3 -W ignore -m models_v2.s18.wj_chk --ro`; `python3 -W ignore -m models_v2.s18.wj_walk --run`
EXPECT: `ro: ok`, rc 0; `--run` — отказ, rc ≠ 0, каталога выходов нет
EVIDENCE: `ro: отказ до записи: W2_STAT_PLAN.md: нет строки `W2-N: …` — регистрация отказана; ключи, реестр, rck не изменены — да` / `ro: ok`, rc 0; `--run` — то же сообщение, rc 1; `ls` — каталога нет (02:41). Отказ пока даёт инфраструктура (нет строки `W2-N:` в плане), а не проверка реестра; после её появления отказ даст `WR.require` (строк W2-J* в реестре нет) — перепроверить после регистрации. **Повтор 02:57:** `ro: отказ до записи: W2-J1: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогона)` / `ro: ok`, rc 0 — отказ теперь даёт проверка реестра.

## G12 — изоляция: скан команды J
CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --wave W2 --team J`
EXPECT: rc 0, нарушений нет
EVIDENCE: `team J: ok`, rc 0 (02:42)

## G13 — все проверки одной командой
CHECK: `python3 -W ignore -m models_v2.s18.wj_chk --all`
EXPECT: все строки `ok`, rc 0
EVIDENCE: inputs, nest, pit, known, fin, ro — `ok`, rc 0, 7,3 с CPU (02:41). Повтор после регистрации (03:28): все `ok`, `ro: зарегистрировано: допуск к счёту; ключи, реестр, rck не изменены — да`, rc 0.

## Стадии Г–Д — счёт и предварительная оценка (после «зарегистрировано», 03:27)

## G14 — счёт: четыре ряда записаны, только в `W2/J/`
CHECK: `python3 -W ignore -m models_v2.s18.wj_walk --run`; `ls data/regen/harj_struct/W2/J`
EXPECT: rc 0; `W2-J1, W2-J1a, W2-J1b, W2-J1c .parquet`
EVIDENCE: `W2-J: записано ['W2-J1', 'W2-J1a', 'W2-J1b', 'W2-J1c'], 3 с`, rc 0; четыре файла по ~150 КБ (03:28). `w1_guard --wave W2 --compare` против снимка до счёта: изменены только `data/regen/harj_struct/W1/.slots/slot{1,2,3}.lock` и `W1/queue.log` — очередь других команд, J её не вызывала (rc 1 по этим файлам).

## G15 — единый оценщик: таблицы записаны, проверка только читает
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --wave W2 --team J`; `… --wave W2 --check J`
EXPECT: rc 0; шесть таблиц `EVAL_*`; `W2 eval --check: ok`
EVIDENCE: `W2 J: таблицы записаны (EVAL_TABLE.csv, EVAL_STATS.csv, EVAL_YEARS.csv, EVAL_CHANGE.csv, EVAL_BLOCKS.csv, EVAL_FACTORIAL.csv), статус «посчитано, предварительно»`, rc 0; `W2 eval --check: ok`, rc 0 (03:29)

## G16 — путь k_m и допуск J1 / J1c (диагностика по выходам, только чтение)
CHECK: `python3 <sp>/kpath.py`; `python3 <sp>/adm.py`
EXPECT: печать числа включённых месяцев, допусков, k ≠ (1, 1); сверка J1 с rck
EVIDENCE: `W2-J1 включённых месяцев 50 допущено 6 k ≠ (1,1): 0 доля 0.000`, `F = rck.F побитно: True`; `W2-J1c … k ≠ (1,1): 23 доля 0.460`; допуск J1 — 2022-10…2023-02, 2023-04, во всех шести финальный argmin по Q_m = (1, 1) (03:29)
