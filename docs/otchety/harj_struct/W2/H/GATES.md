# W2-H — гейты (стадии А и В; Г–Д — после «зарегистрировано»)

Исследователь-разработчик H. Шаблон — `templates/GATES.md`. Гейты записаны до работы стадии В (02:41 по `date`); EVIDENCE — фактический вывод последнего прогона 02:54. Закрыто 14 из 16; R1, R2 — после регистрации (сторож `w1_reg.require` отказывает до неё: проверено, rc 1).

## Стадия А
- **A1** карточка `CARD.md`: 12 разделов (Гипотеза, Гибрид (Ж-276 п. 1), Формула, Ряды, Отличие, Входы, Условие запуска, Критерии, Проверки, Риски, Счёт, Отступления).
  CHECK: `grep -c "^## " docs/otchety/harj_struct/W2/H/CARD.md` · EXPECT: 12 · EVIDENCE: `12`
- **A2** манифест `REG.json`: sha карточки, 6 строк, роли main/abl/ablx/ctrl×3, `kind` у abl и ablx, без архивной абляции, каталог выходов пуст.
  CHECK: `python3 scratchpad/w2/h/check_reg.py` · EXPECT: `ok`, rc 0 · EVIDENCE: `REG.json: строк 6, роли ['main', 'abl', 'ctrl', 'ablx', 'ctrl', 'ctrl'], sha карточки a46a4d0f5fb2` / `ok` / rc=0
- **A3** регистратор принимает манифест (сухой прогон на копии).
  CHECK: `python3 -W ignore -m models_v2.s18.w1_reg --wave W2 --dry-run H` · EXPECT: rc 0 · EVIDENCE: `сухой прогон H: строк 6; n_base 933, n_wide_base 3571 -> N 981, N_wide 3667` / `10 отказов до записи, … боевые файлы не тронуты: True -> ok`, rc=0 (первый прогон 02:52 — отказ «у abl и ablx обязателен kind»: план v2 появился во время работы; манифест исправлен)

## Стадия В (до регистрации: без потерь, QLIKE, λ, G на целях t⁺ D_M; ничего в `data/regen/harj_struct/W2/H/`)
- **V1** склад `wh-1` в scratchpad: Σy = RV, профиль, K1 дня s.
  CHECK: `wh_data --write-scratch`, `--info` · EXPECT: rc 0, ok · EVIDENCE: `записано 3124 сессий`; `--info`: «сессий 3124 (2014-06-02…2026-11-10), с 2017-01-03 2473, без K1 с 2017 21; Σy/RV−1 ≤ 4.4e-16; Σm−K ≤ 2.8e-14; баров по правилу профиля 1060; v wh-1, код 487623eb236a» / `--info: ok`, rc=0
- **V2** градиент torch = численному.
  CHECK: `wh_chk --grad` · EXPECT: `grad: ok` · EVIDENCE: dyn μ=0,5 9.58e-11; stat 6.09e-11; dyn μ=0 5.61e-11 / `grad: ok`
- **V3** вложение на реальных входах.
  CHECK: `wh_chk --nest` · EXPECT: `nest: ok` · EVIDENCE: «дней 2198; F(cfg8)/W5-G − 1 ≤ 0.00e+00; κ₀ = 0 — 3 случайных θ; сборка при θ = 0 — F = W5-G побитно» (боевая `wh_walk.assemble`, d, t_plus, rv = rck побитно; нетавтологичность: κ₀ > 0 меняет ψ) / `nest: ok`
- **V4** PIT состояний на реальном пути.
  CHECK: `wh_chk --pit` · EXPECT: `pit: ok` · EVIDENCE: «порча баров после 2023-06-15, сессий ≤ D0 с 2017 — 1605; мутант ловится True» (dyn k1, dyn rvp, stat) / `pit: ok`
- **V5** вспомогательные выборки ⊂ [2017-01-03; cut].
  CHECK: `wh_chk --aux` · EXPECT: `aux: ok` · EVIDENCE: «активных месяцев 75, блоков 225, мутант пойман 225» / `aux: ok`
- **V6** перестановка H1d.
  CHECK: `wh_chk --perm` · EXPECT: `perm: ok` · EVIDENCE: «дней 2198, порядок изменён у 1.0000, |Δψ stat| ≤ 1.8e-15» / `perm: ok`
- **V7** положительность и конечность.
  CHECK: `wh_chk --pos` · EXPECT: `pos: ok` · EVIDENCE: «12 случайных θ в границах, φ_max = 0.998972» / `pos: ok`
- **V8** известный ответ и PIT прохода на синтетике.
  CHECK: `wh_chk --syn` · EXPECT: `syn: ok` · EVIDENCE: «φ½ истина 0.9500 оценка 0.9473; κ₀ 0.060 / 0.054; ν 6.00 / 5.68»; «κ₀ = 0: κ̂₀ = 0.0008»; «полная: потеря 0.20595 против θ = 0 0.21244; φ̂_N 0.359 (истина 0.60)»; «walkpit: пул 700, активен True, λ* 0.1, C месяца не изменился от порчи будущего: True»; «θ финала не зависит от баров после D: True; мутанты ловятся: пул + 1 True, сессия + 1 True»; W2-H1c = cfg8·e^{log1p(expm1(c_N)Σw)}, W2-H1d конечен и ≠ W2-H1 / `syn: ok`
- **V9** изоляция.
  CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --wave W2 --team H` · EXPECT: rc 0 · EVIDENCE: `team H: ok`, rc=0 (первый прогон — «wh_walk.py:158: запись вне своих путей: f»; запись кэша вынесена в `_save(path, …)` с путём-параметром, как правило сканера). `--compare` не запускался: снимка W2 (`w2/infra/guard_snapshot.json`) нет — его делает инженер.
- **V10** проверки только читают.
  CHECK: `wh_chk --all` · EXPECT: `wh_chk: ok`, rc 0 · EVIDENCE: все 8 шагов ok; sha rck, rcd, w5g, x1, W1-A1, CHECKPOINT, ALL_TRIALS и деревьев `W2/H` до и после совпали / `wh_chk: ok`, rc=0
- **V11** замер времени.
  CHECK: `wh_chk --time` · EXPECT: ≤ 12 с · EVIDENCE: «подгонка W2-H1 (3 старта), сессий 2346, пар 1599: 2.1 с» / `time: ok`

## После «зарегистрировано» (03:27; до счёта рядов)
- **R0** склад в `W2/H/store/` (версия wh-1). CHECK: `wh_data --write`, `--info` · EXPECT: rc 0, ok · EVIDENCE: «записано 3124 сессий в …/W2/H/store/wh_store.npz»; `--info: ok`, rc=0 (03:28)
- **R1** PIT прохода на реальном пути (порча RV t⁺ > D и баров после месяца; мутант «пул D+1»), месяцы 2021-03-01, 2024-09-02.
  CHECK: `wh_chk --walkpit` · EXPECT: `walkpit: ok` · EVIDENCE: «walkpit 2021-03-01: пул 795, активен True; мутант ловится True»; «walkpit 2024-09-02: пул 1641, активен True; мутант ловится True» / `walkpit: ok`, rc=0
- **R2** условие запуска L-H.
  CHECK: `wh_chk --lh` · EXPECT: «ИСТИННО» · EVIDENCE: «θ_aux [4.238, −2.828, 0.045, −0.508, 20.0, 0.5, 0.0, 0.0067]; дней 2197; corr(Q, Q̄) = 0.8782; corr(Q − Q̄, ln s_d) = 0.2920; max φ_j = 0.99551; κ₀ = 0.0450 -> условие ИСТИННО», rc=0. Своя ошибка: первый прогон брал ln от s_d Y-A, который уже логарифм доли, — 614 дней вместо 2197 (вердикт тот же, ИСТИННО, corr 0.9206 / 0.1489); исправлено до счёта, s_d берётся как есть.

## Стадии Г–Д
- **G1** шесть рядов через `w1_queue --wave W2 --team H` (по 4 части + сборка). CHECK: `scratchpad/w2/h/rc.log` · EXPECT: все rc=0 · EVIDENCE: 22 строки rc=0, 03:56…04:21, «done»; шесть parquet по 2198 строк
- **G2** единый оценщик. CHECK: `w1_eval --wave W2 --team H` · EXPECT: rc 0 · EVIDENCE: «таблицы записаны (EVAL_TABLE…EVAL_FACTORIAL), статус «посчитано, предварительно»», rc=0
- **G3** проверка оценщика только читает. CHECK: `w1_eval --wave W2 --check H` · EXPECT: ok · EVIDENCE: «W2 eval --check: ok», rc=0
- **G4** изоляция после счёта. CHECK: `w1_guard --wave W2 --team H` · EXPECT: rc 0 · EVIDENCE: `team H: ok`, rc=0
