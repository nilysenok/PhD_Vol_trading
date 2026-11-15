# W1-B — гейты (polnota.md А). Стадия А; гейты стадий В–Д дописываются после «зарегистрировано»

Рабочий каталог — корень репозитория; `B=docs/otchety/harj_struct/W1/B`. Проверено 15.11.2026 14:49 по `date`.

- **G1** Карточка есть, не длиннее двух страниц.
  CHECK: `wc -w $B/CARD.md` · EXPECT: ≤ 1600 слов · EVIDENCE: `1499 CARD.md`
- **G2** Манифест — корректный JSON.
  CHECK: `python3 -m json.tool $B/REG.json` · EXPECT: rc 0 · EVIDENCE: rc=0
- **G3** sha карточки в манифесте = sha текущей карточки.
  CHECK: `shasum -a 256 $B/CARD.md`; `grep -o '"card_sha256": "[0-9a-f]*"' $B/REG.json` · EXPECT: одинаковые · EVIDENCE: оба `9ebca8cae8afc15291b73fb129a10d5bdf254ebb62aa917f66c0c01113acb2cb`
- **G4** Один основной пилот и два контроля.
  CHECK: `grep -c '"status": "кандидат' $B/REG.json`; `grep -c '"status": "контроль' $B/REG.json` · EXPECT: 1; 2 · EVIDENCE: 1; 2
- **G5** Манифест принимается регистратором (сухой прогон на копиях, боевые файлы не тронуты).
  CHECK: `python3 -W ignore -m models_v2.s18.w1_reg --dry-run B` · EXPECT: rc 0, «… -> ok» · EVIDENCE: «сухой прогон B: 6 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok», rc=0
- **G6** До регистрации нет ни одного выхода команды.
  CHECK: `ls -A data/regen/harj_struct/W1/B` · EXPECT: каталога нет или пуст · EVIDENCE: «No such file or directory»
- **G7** Пути, на которые ссылается карточка, существуют.
  CHECK: `ls` двенадцати путей карточки (v6_4_an.py, NSR3_CANDIDATES.md, W2_INVENTORY.md, r_walk.py, S_R_SPEC.md, S_AM_SPEC.md, S_AC_SPEC.md, z_model.py, S_IV_SPEC.md, S_LINE_FINAL.md, S_R_REPORT.md, CM/feat.parquet) · EXPECT: rc 0 · EVIDENCE: rc_paths=0
- **G8** (ручной: сравнение формул командой не выражается) Точного дубля нет: V6-4 (`models_v2/s13/v6_4_an.py:1–3`) и К4 (`NSR3_CANDIDATES.md:60`) дают F = база·M_d (среднее отношения соседей). W1-B1 даёт M ≡ 1: аналоги взвешивают потерю обучения C-K внутри R, локальный уровень поглощён m^w. EVIDENCE: формулы прочитаны в источниках 15.11 14:44–14:47; сравнение — `CARD.md` разд. 4.

Закрыто 8 из 8 (стадия А).

## Стадия В–Г (реализация и проверки до счёта; начата по сообщению координатора до регистрации)

Код: `models_v2/s18/wb_core.py`, `wb_walk.py`, `wb_syn.py`, `wb_chk.py`. Все CHECK — `python3 -W ignore -m models_v2.s18.wb_chk <флаг>`; общий — `--all --procs 3` через `w1_queue run --team B --threads 3`.

Прогон `--all --procs 3` через очередь: 15.11.2026 15:06:58–15:14:25 по `date`, rc 0; вывод — `tasks/b95nlu9d8.output` в scratchpad сессии.

- **G9** Изоляция: запись только в свои пути, без чужих модулей, без `.roll(` и литералов общего состояния. CHECK: `--iso` · EXPECT: «iso: … ok» · EVIDENCE: «iso: скан w1_guard для wb_*: ok» (первый прогон 15:05 нашёл запись по пути-параметру в `wb_walk.walk` — исправлено: кэш только под литералом scratchpad `w1/b/work`)
- **G10** Даты и цель: sha t⁺ и пар = плану; d, t_plus, rv = rck побитно. CHECK: `--dates` · EXPECT: True · EVIDENCE: «sha t⁺ 09e01f40b0b7…, пар eac29f43cafc…; d, t_plus, rv = rck побитно: True»
- **G11** Склад состояния: `cm_feat.build()` = `feat.parquet` (c_m, c_w, sc) побитно; z конечен. CHECK: `--feat` · EXPECT: True · EVIDENCE: «build() = feat.parquet по c_m, c_w, sc на D_M побитно, z конечен: True»
- **G12** Тождества при w ≡ 1: квантиль ≤ 1e-14; потеря и градиент ≤ 1e-12; |Δθ| fit_w/fit_r ≤ 1e-6. CHECK: `--ident` · EXPECT: нарушений 0 · EVIDENCE: «max |Δθ| fit_w/fit_r = 5.7e-16; нарушений 0»
- **G13** Веса: мультимножества sim = perm = rec, perm детерминирован, rec по t⁺, w > 0 ≤ k, веса не видят z вне T ∪ {q}, отказ q ∈ T. CHECK: `--weights` · EXPECT: нарушений 0 · EVIDENCE: «24 запросов; … нарушений 0»
- **G14** Вложение w ≡ 1 = S-RCK побитно по всем 106 месяцам. CHECK: `--nest` · EXPECT: True · EVIDENCE: «unif через wb_walk = rck.parquet побитно: True; max отн. |ΔF| = 0.0e+00»
- **G15** PIT на реальном пути (цель — синтетика мира 0): порча после D не меняет выбор; порча после конца месяца и Y пар t⁺ > D не меняет ничего; 4 месяца (sim × 2, perm, rec). CHECK: `--pit` · EXPECT: все True · EVIDENCE: sim 2022-04-29 True/True; sim 2023-10-02 True/True; perm 2025-09-01 True/True; rec 2024-06-03 True/True
- **G16** Синтетический допуск под риск 1: мир A — sim лучше unif ≥ 6 из 8. CHECK: `--syn --procs 3` · EXPECT: ≥ 6 · EVIDENCE: «мир A — sim лучше unif в 8 из 8 (нужно ≥ 6); мир 0 — побед 3 из 4 (диагностика)». В мире A Δ от −5,1 до −45,7 %; в мире 0 (зависимости нет) Δ −1,27 … +0,31 % — ложный выигрыш на синтетике до ~1 %.
- **G17** Проверки только читают: sha охраняемых файлов и список `W1/B` до и после `--all` равны; rc 0. CHECK: `--all --procs 3` · EXPECT: «wb_chk …: ok», rc 0 · EVIDENCE: «wb_chk --dates --feat --ident --weights --nest --pit --syn --iso: ok», rc=0

Закрыто 17 из 17 (стадии А–Г). Счёт рядов на D_M — после «зарегистрировано» (стадия Д: гейты дописываются).

## Стадия Д (после «зарегистрировано» координатора)

- **G18** Три прохода через очередь, по 1 потоку, параллельно. CHECK: `w1_queue run --team B --threads 1 -- … wb_walk --run sim|perm|rec` · EXPECT: rc 0, 2198 строк · EVIDENCE: 15:35:50–15:47:37 по `date`: «W1-B1: записано 2198 строк, 695 с», «W1-B1a: … 704 с», «W1-B1b: … 682 с», rc 0 ×3
- **G19** Выходы корректны. CHECK: `wb_chk --out` · EXPECT: ok · EVIDENCE: три ряда «2198 строк, d, t_plus, rv = rck, F > 0 и конечен: True», «wb_chk --out: ok», rc 0
- **G20** Единый оценщик пишет таблицы команды. CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --team B` · EXPECT: rc 0, `EVAL_*.csv` в `W1/B` · EVIDENCE: **не закрыт.** rc 1: «роли команды B: id манифеста [] ≠ id ключа […]». Причина: в ключе `S.W1.B.registered` стоит `roles: {}`. `w1_eval_cfg.roles` (строка 111) принимает пустой dict за роли ключа и не переходит к REG.json, хотя `reg_sha256` ключа совпадает с REG.json (ba1508fc…). Модуль чужой, не правил. Предварительные числа получены тем же `w1_eval.compute` в памяти, без записи файлов (scratchpad `w1/b/eval_preview.py`: пустые roles/bases удаляются в копии CHECKPOINT в памяти); роли вышли main = W1-B1, abl = W1-B1a, ctrl = W1-B1b; sha CHECKPOINT до и после — 14d55823410c56ea.

Закрыто 19 из 20; G20 — передача координатору и статистику.
