# GATES — W3-K, стадии А и В (вероятностное внутридневное состояние), исследователь-разработчик K, 16.11.2026

Шаблон — `templates/GATES.md`. Гейты записаны до работы стадии А (03:20 по `date`); EVIDENCE — фактический вывод прогонов 03:30–03:31. До регистрации: без потерь, QLIKE и подгонок на реальной RV t⁺ D_M; ничего в `data/regen/harj_struct/W3/K/`. Закрыто 15 из 17; R1, R2 — после «зарегистрировано» (сторож `w1_reg.require` отказывает до неё: проверено, rc 1). Полный лог `--all` — scratchpad `w3/k/chk_all.log`.

## Стадия А
## A1 — карточка CARD.md: 12 разделов (Гипотеза, Гибрид, Формула, Ряды, Отличие, Согласование с H, Входы, Условие запуска, Критерии, Проверки, Риски и счёт, Отступления)
CHECK: `grep -c "^## " docs/otchety/harj_struct/W3/K/CARD.md`
EXPECT: 12
EVIDENCE: `12` (sha256 карточки `90a3d2241e22…`)

## A2 — REG.json: card_sha256 = sha256 CARD.md, 6 строк (≤ rmax 6), роли main/abl/ablx/ctrl×3, kind у abl и ablx, без cell/refit/архивной абляции
CHECK: `python3 -W ignore /private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w3/k/check_reg.py`
EXPECT: `ok`, rc 0
EVIDENCE: `REG.json: строк 6, роли ['main', 'abl', 'ablx', 'ctrl', 'ctrl', 'ctrl'], sha карточки 90a3d2241e22` / `ok` / rc=0

## A3 — регистратор принимает манифест (сухой прогон на копии, боевые файлы не тронуты)
CHECK: `python3 -W ignore -m models_v2.s18.w1_reg --wave W3 --dry-run K`
EXPECT: rc 0, N 1005 / 3715
EVIDENCE: `сухой прогон K: строк 6; n_base 981, n_wide_base 3667 -> N 1005, N_wide 3715` / `10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok`, rc=0

## Стадия В
## B1 — склад состояний `wk-1` в scratchpad: Σy = RV, маска дней, z конечны вне маски
CHECK: `python3 -W ignore -m models_v2.s18.wk_data --write-scratch`, затем `--info`
EXPECT: rc 0, `--info: ok`
EVIDENCE: `записано 3124 сессий в …/w3/k/wk_store.npz`; `--info`: «сессий 3124 (2014-06-02…2026-11-10), с 2017-01-03 2473; сессий с 2017 без z1 21, без z2 0, без z3 0; баров по правилу профиля 1060; v wk-1, код a5f009161d71»; «z на днях D_M (вне маски 2197 из 2198)» / `--info: ok`, rc=0

## B2 — входы: sha rck, списков t⁺ и пар; архивные ряды (rck, rcd, W1-A1, K1) не изменены до и после проверок
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --inputs`
EXPECT: `inputs: ok`
EVIDENCE: «rck 97d6fff21834… t⁺ 09e01f40b0b7… пары eac29f43cafc…, n = 2198; архивы rck 97d6fff21834, rcd 88b6b8e2e25f, W1-A1 6dc5a72b6c9a, k1 c1e4b23d67ee» / `inputs: ok`; в `--all` «только чтение … равны: True»

## B3 — вложение: до включения, в днях маски и при z̃ ≡ 0 все шесть рядов = S-RCK (копия) / F⁰·mean_T U (1e-12); сборка на реальных входах без цели — F = S-RCK побитно при «выключенном» слое
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --nest`
EXPECT: `nest: ok`
EVIDENCE: «пустой пул (реальные входы, без подгонки) → F = S-RCK побитно у шести рядов: True»; «z ≡ const → F = F⁰·mean_T U у шести рядов, max отн. 6.66e-16; маска и неактивные месяцы — копия F⁰ побитно: True»; нетавтологичность «max |ln F(K1)/F(K1d)| = 1.264» / `nest: ok`

## B4 — известный ответ: гетероскедастичная нормаль восстанавливает b, s; h = μ + σ²/2 = ln E[U|x]; мутанты «без σ²/2», «σ вместо σ²», «σ²/2 дважды» ловятся
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --known`
EXPECT: `known: ok`
EVIDENCE: «max |Δb| 0.0013, |Δs| 0.0026»; mean(U·e^{−h}) по децилям σ: истина (0.988, 1.004), «без σ²/2» (1.046, 1.433), «σ вместо σ²» (0.877, 0.938), «σ² вместо σ²/2» (= σ²/2 дважды) (0.7, 0.954) — пойманы; прямой QLIKE FOC 2.4e-10, лог-линейное среднее max |Δ| 0.0022 / `known: ok`

## B5 — PIT на боевом пути `wk_walk.walk` (синтетическая RV): порча RV пар с t⁺ > D*, F⁰ и z после d* не меняет прогнозы ≤ d* побитно; мутант «закрыто + 1» расходится; T ∌ пар t⁺ > D
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --pit`
EXPECT: `pit: ok`
EVIDENCE: d* = 2021-06-08, 2024-01-08, 2026-07-14 — «шесть рядов ≤ d* побитно: True; порча пары t⁺ = 2021-06-01 / 2024-01-03 / 2026-07-01 (в пуле месяца) меняет W3-K1: True»; «мутант пула «закрыто + 1» отказан сторожем прохода: True» (мутант ловится отказом прохода, а не расхождением прогноза — сторож стоит раньше); «|T| = |P \ маска| во всех месяцах: True» / `pit: ok`

## B6 — PIT признаков: склад, собранный по барам ≤ cut, совпадает со складом по всем барам на сессиях ≤ cut (побитно), три cut
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --pitz`
EXPECT: `pitz: ok`
EVIDENCE: cut 2019-06-28 (1279 сессий), 2022-03-25 (1952), 2024-12-30 (2653): «склад по барам ≤ cut = полному побитно: True; мутант «z2 сессии s+1» пойман: True» / `pitz: ok`

## B7 — равенство условий абляции K1a: тот же x, обрезка, штраф, пул, маска, калибровка и обрезка формы — общий код (проверка по вызовам), отличается только оценщик формы
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --same`
EXPECT: `same: ok`
EVIDENCE: «T, XT, XR у K1a, K1b, K1d = W3-K1 во всех месяцах: True; параметры K1b = K1 побитно: True; |T| у K1c = W3-K1: True; у K1e |T| = |P \ своя маска|: True» / `same: ok` (проверка — по sha T, XT, XR каждого месяца, а не по вызовам: оба ряда идут одной функцией `wk_walk.walk`)

## B8 — синтетика под риск механизма (вред в единицах QLIKE, порог объявлен до счёта): нуль — средняя цена K1 к F⁰ ≤ 0,50 % по 5 повторам; сигнал масштаба — K1 лучше F⁰; F > 0 и конечен у всех шести рядов
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --syn`
EXPECT: `syn: ok`
EVIDENCE: нуль (seed 10…14), цена к F⁰, %: K1 0.356 [0.692, 0.128, 0.482, 0.382, 0.096], K1a 0.354, K1b 0.295, K1c 0.379, K1d 0.126, K1e 0.317; сигнал масштаба (seed 0), к F⁰, %: K1 −23.295, K1a −12.512, K1b +0.908, K1c −22.354, K1d −1.011, K1e +0.276 (F⁰ 0.18695, оракул 0.13694) / `syn: ok`

## B9 — сдвиг K1e: ровно 252 сессии склада раньше, без переноса; у строк активных месяцев источник есть (вне маски)
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --shift`
EXPECT: `shift: ok`
EVIDENCE: «источник = позиция − 252 сессии склада, без переноса: True; лаг 252/252; активных строк без сдвинутого z 21 (все в маске K1e: True); маска K1e 22 строк: 2022-04-29…2023-05-02» / `shift: ok` (отступление от EXPECT: у 21 активной строки источника нет — они в маске K1e, F = F⁰; раскрыто в CARD «Входы»)

## B10 — условие запуска L-K по входам (без целей): попарно |corr(z_k, z_l)| < 0,9 на днях D_M, sd > 0, маска ≤ 1 % дат
CHECK: `python3 -W ignore -m models_v2.s18.wk_chk --cond`
EXPECT: `cond: ok`
EVIDENCE: «x main — sd [0.614 0.453 0.843], max |corr| 0.295»; «x har — max |corr| 0.281»; «маска: основной x 1 (2022-04-29), x K1c 1, x K1e 22» / `cond: ok`

## B11 — сторож: `w1_guard --wave W3 --team K` пуст; `wk_chk --all` ничего не пишет (sha до и после); каталог `data/regen/harj_struct/W3/K` пуст или отсутствует
CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --wave W3 --team K`; `python3 -W ignore -m models_v2.s18.wk_chk --all`
EXPECT: rc 0 оба; `all: ok`
EVIDENCE: `team K: ok`, rc=0; `--all`: 12 проверок ok, «только чтение (sha архивов, реестра, склада и выходов W3/K до и после равны): True», `all: ok`, rc=0 (03:30:34); `ls data/regen/harj_struct/W3` — «No such file or directory»

## B12 — счёт: `wk_walk --run` отказывает до регистрации (rc 1); оценка времени одного ряда на синтетике реального размера
CHECK: `python3 -W ignore -m models_v2.s18.wk_walk --run wk1` ; `python3 -W ignore -m models_v2.s18.wk_chk --time`
EXPECT: rc 1 «нет в реестре»; время напечатано
EVIDENCE: «W3-K1: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогона)», rc=1; «CPU-секунд на проход ряда: wk1 0.12, wk1a 0.06, wk1b 0.09, wk1c 0.09, wk1d 0.02, wk1e 0.09»

## Стадии Г–Д (после «зарегистрировано»)
## R1 — шесть рядов `data/regen/harj_struct/W3/K/*.parquet`, d, t_plus, rv = rck побитно
CHECK: `python3 -W ignore -m models_v2.s18.wk_data --write`; `python3 -W ignore -m models_v2.s18.wk_walk --run <var>` ×6
EXPECT: rc 0
EVIDENCE: (03:52–03:53, после регистрации 03:52) склад «записано 3124 сессий в …/W3/K/store/wk_store.npz», rc 0, `--info: ok`; шесть `--run` rc 0: «активных месяцев 75, строк маски 1 (K1e — 22), строк с обрезкой формы 4 / 3 / 4 / 4 / 0 / 5»; d, t_plus, rv = rck побитно (проверка в `run` и в scratchpad `w3/k/diag.py`); `wk_chk --all` после счёта — `all: ok`, только чтение True (03:54)

## R2 — предварительная строка оценщика
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --wave W3 --team K`
EXPECT: rc 0
EVIDENCE: «W3 K: таблицы записаны (EVAL_TABLE…FACTORIAL), статус «посчитано, предварительно»», rc 0; QLIKE W3-K1 0,214039 — совпадает с независимым пересчётом `diag.py` (6 знаков)

## ABANDON
(нет)

## Реестр
закрыто 17 из 17; ABANDON: 0; pending: 0. Статус результата — «посчитано, предварительно» (независимой проверки ещё нет; `VERIFY.md` — у проверяющего).
