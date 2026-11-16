# GATES — W3 команда M (промежуточная амплитуда одной поправки на уровне конечного прогноза), исследователь-разработчик, 16.11.2026 03:18 по `date`

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w3/m`, `<корень>` = `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`. До «зарегистрировано» — потерь, QLIKE и a на реальных целях t⁺ D_M нет; в `data/regen/harj_struct/W3/M/` ничего не пишется. До карточки прочитаны только F (без rv) двух сохранённых рядов: число дат с δ ≠ 0 и квантили δ (`<sp>/schema.py`).

## Стадия А — карточка и манифест

## G1 — карточка записана, ≤ 2 страниц (≤ 130 строк)
CHECK: `wc -l docs/otchety/harj_struct/W3/M/CARD.md`
EXPECT: ≤ 130
EVIDENCE: `55 docs/otchety/harj_struct/W3/M/CARD.md` (03:23)

## G2 — манифест: JSON, team M, одна строка main; `abl` = S-RCK, `abl1` = W1-A, `amp` = "pit", `amp_form` = "geo" (W3_STAT_PLAN разд. 2)
CHECK: `python3 -W ignore <sp>/reg_chk.py <корень>`
EXPECT: `team M; rows 1; main W3-M1; abl S-RCK; abl1 W1-A; amp pit; amp_form geo` / `sha ok` / `ok`, rc 0
EVIDENCE: `team M; rows 1; main W3-M1; abl S-RCK; abl1 W1-A; amp pit; amp_form geo` / `sha ok` / `ok`, rc 0 (03:24). Дополнительно `w1_reg --wave W3 --dry-run M`: N 1005 / 3715, строк 1, боевые файлы не тронуты: True, но rc 1 — «reserve: регистрация не отказала»: мутация сухого прогона занимает res − 1 = 23 ряда, при манифесте из 1 строки 23 + 1 = 24 ≤ 24 — по плану разд. 5 регистрация законна; дефект сухого прогона для однострочного манифеста (`w1_reg_dry.py:88–90`), не манифеста. ❓ инженеру.

## G3 — `card_sha256` = sha256 `CARD.md`
CHECK: тот же `reg_chk.py`
EXPECT: `sha ok`
EVIDENCE: `sha ok`, sha256 `f3bd403e6188d6ac18b08c39ae1a820fc9319b99a3bda1aa7e65a36fdffddd11` (03:24)

## G4 — адресная проверка новизны: в карточке пути V4 B2, NTP2/X1, V1, RQC, R (λ), W1-A, S-IV, X4
CHECK: `grep -c "v4_b_ops.py\|v4_b_fit.py\|v4_ntp_state.py\|de_e1_state.py\|v4_rqc\|S_R_SPEC.md\|W1/A/CARD.md\|iv_\|de_e4_core.py\|W2_INVENTORY.md" docs/otchety/harj_struct/W3/M/CARD.md`
EXPECT: ≥ 6 (строк с путями)
EVIDENCE: `9` (03:24)

## G5 — до регистрации нет выходов команды M
CHECK: `ls data/regen/harj_struct/W3/M`
EXPECT: каталога нет или пуст
EVIDENCE: `ls: data/regen/harj_struct/W3/M: No such file or directory` (03:24; каталога `W3/` в `data/regen/harj_struct` нет)

## Стадия В — реализация и проверки до расчёта (без реальной RV D_M)

## G6 — статический скан изоляции команды M
CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --wave W3 --team M`
EXPECT: нарушений нет, rc 0
EVIDENCE: `team M: ok`, rc 0 (03:22)

## G7 — все проверки до счёта: `wm_chk --all` (nest, syn, pit, bound, iden, guard, ro), rc 0
CHECK: `python3 -W ignore -m models_v2.s18.wm_chk --all`
EXPECT: строки `nest ok`, `syn ok`, `pit ok`, `bound ok`, `iden ok`, `guard ok`, `ro ok`, итог `wm_chk: ok`, rc 0
EVIDENCE: rc 0, 5,2 с (03:22); повтор 03:25 после усиления pit (порча ещё и F₀, F₁ дней d > D₀) — те же строки, rc 0, `team M: ok`. nest: a = 1 max отн. 5,55e-16, a = ½ тождество 4,44e-16, 649 дат δ = 0 — F = F₀ побитно. syn: a* 0,2 / 0,5 / 0,8 → â 0,2050 / 0,5077 / 0,7996; бисекция = минимуму `metrics.qlike` (scipy) до 1e-7; a* = 1 → 0,95, a* = 0 → 0,05. pit: D₀ 2021-11-01, 2023-03-01, 2025-06-02 — честный путь не меняется, мутанты «закрыто + 1» и «пул по всем датам» пойманы на каждом. bound: 106 переоценок, 75 с δ ≠ 0, 12 с A0, первая с n_pool ≥ 252 — 2021-08-02 (254). iden: 2198 строк, тождество 6,66e-16. guard: отказ «W3-M1: нет в реестре … счёт отказан», файлов 0. `ro ok`, `wm_chk: ok`.

## G8 — запись до регистрации отказана, ничего не создано
CHECK: `python3 -W ignore -m models_v2.s18.wm_amp --run` (ожидается отказ), затем `ls data/regen/harj_struct/W3/M`
EXPECT: rc ≠ 0, сообщение «нет в реестре … счёт отказан»; каталога нет или пуст
EVIDENCE: `W3-M1: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогона)`, rc 1; `ls`: No such file or directory (03:23)

## G9 — CLI без ключа не молчит (№ 187)
CHECK: `python3 -W ignore -m models_v2.s18.wm_amp`
EXPECT: rc ≠ 0, «укажите --run или --check»
EVIDENCE: `укажите --run или --check`, rc 1 (03:23)

## Стадии Г–Д — после «зарегистрировано» (03:33, сообщение координатора; W3-M1 — строка 217 ALL_TRIALS)

## G10 — счёт: 2198 строк, d, t_plus, rv = rck побитно, F > 0, тождество geo
CHECK: `python3 -W ignore -m models_v2.s18.wm_chk --all` (до счёта), `python3 -W ignore -m models_v2.s18.wm_amp --run`, `python3 -W ignore <sp>/post.py <корень>`
EXPECT: rc 0; `строк 2198; d, t_plus, rv = rck побитно: True; F > 0 и конечен: True`; тождество ≤ 1e-12
EVIDENCE: `wm_chk: ok` rc 0 (03:44); `W3-M: записано W3-M1, 0.1 с` rc 0; post.py: `строк 2198; … True; … True`, тождество 4,44e-16, a ∈ [0,5000; 0,9500]; независимый QLIKE 0,214010, Δ к S-RCK −0,473 %, к W1-A +0,025 %, к S-RCD −0,387 % (03:44)

## G11 — единый оценщик и проверка только чтением
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --wave W3 --team M`; `… --wave W3 --check M`
EXPECT: таблицы записаны, статус «посчитано, предварительно», rc 0; `W3 eval --check: ok`, rc 0
EVIDENCE: шесть таблиц `EVAL_*.csv`, rc 0; `--check`: `H-M1 Δ -0.4729 %, p Холма N 1 …`, `W3 eval --check: ok`, rc 0 (03:45). QLIKE оценщика = независимому (0,21400987534). `w1_guard --wave W3 --compare` к снимку 03:44: rc 1 — изменения только чужие (W2_SUMMARY.csv, контрольная точка, `W2/G/perm/*`, `W2/I/REPORT.md`), файлов M в охраняемых путях нет.

## G12 — предварительная строка и текст отчёта — в ответе координатору
CHECK: ручной (текст ответа; файл REPORT.md кладёт координатор)
EXPECT: строка с QLIKE, Δ и интервалами к S-RCK, W1-A, S-RCD, K2, K3, p исходное и Холма раздельно, путь a, годы, компенсация, пять статусов
EVIDENCE: ответ 03:46 (числа — `EVAL_TABLE.csv`, `EVAL_STATS.csv`, `EVAL_YEARS.csv`, `EVAL_CHANGE.csv`, `EVAL_BLOCKS.csv`, post.py)
