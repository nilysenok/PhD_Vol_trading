# GATES — W1 / команда A, стадия А (карточка и манифест до расчёта) — исследователь-разработчик A, 15.11.2026 (гейты записаны до карточки, 14:49 по `date`)

Задание: `docs/zadaniya/2026-11-15_w1_team.md` (X = A), пакет `docs/zadaniya/2026-11-15_w1_paket.md`, блок Ж-274 «КОМАНДА A». Стадия А: без прогнозов, потерь, QLIKE, λ, G на целях t⁺ окна D_M; в `data/regen/harj_struct/W1/A/` ничего не пишется.

## G1 — карточка есть и не длиннее двух страниц
CHECK: `python3 /private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/a/wa_stage_a_chk.py`
EXPECT: строка `G1 ok`: CARD.md существует, ≤ 12 000 символов, в ней есть разделы «Гипотеза», «Формула», «Отличие», «Входы», «Обучение», «Абляция», «Критерии», «Риски», «Счёт»
EVIDENCE: `G1 ok 9379 символов, 12 разделов`, rc 0 (14:53)

## G2 — каждый путь из раздела «Отличие» карточки существует
CHECK: тот же скрипт
EXPECT: строка `G2 ok N путей` (N ≥ 10), ни одного отсутствующего пути
EVIDENCE: `G2 ok 13 путей`, rc 0 (14:53)

## G3 — манифест: sha карточки, один кандидат, контроли помечены
CHECK: тот же скрипт
EXPECT: строка `G3 ok`: REG.json — валидный JSON, team = "A", card_sha256 = sha256(CARD.md), id W1-A1, W1-A1a, W1-A1b, ровно одна строка со статусом «кандидат на проверку (Ж-274)», остальные «контроль (не кандидат)», поля ровно id/name/formula/params/status
EVIDENCE: `G3 ok sha a16781c35c3e, строк 3`, rc 0 (14:53). Отступление от EXPECT: к пяти полям добавлено необязательное `role` (main / abl / ctrl) — по плану статистика `W1_STAT_PLAN.md` разд. 2 (записан 14:46, прочитан после записи гейта); скрипт проверяет пять полей + `role` и порядок ролей.

## G4 — регистратор принимает манифест на копиях (боевые файлы не меняются)
CHECK: `python3 -W ignore -m models_v2.s18.w1_reg --dry-run A`
EXPECT: код 0, вывод без FAIL; sha CHECKPOINT и ALL_TRIALS до и после совпадают (печатает сам сухой прогон)
EVIDENCE: `сухой прогон A: строк 3; n_base 885, n_wide_base 3475 -> N 933, N_wide 3571`; `10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok`, rc 0 (14:53:36). sha256 CHECKPOINT 96756107…031d и ALL_TRIALS 260acebc…4b0a до и после — совпадают.

## G5 — до регистрации ничего не посчитано и не записано в каталог выходов
CHECK: тот же скрипт (проверяет, что `data/regen/harj_struct/W1/A/` отсутствует или пуст и что `models_v2/s18/wa_*.py` нет)
EXPECT: строка `G5 ok`
EVIDENCE: `G5 ok`, rc 0 (14:53)

# Стадия В — реализация и проверки до расчёта (по сообщению координатора; гейты записаны во время первого прогона `--all`, запущенного 15:07:06 по `date`, до его результата — исправление: прежняя метка «15:12» в этой строке была поставлена не по `date`)
До «зарегистрировано»: в `data/regen/harj_struct/W1/A/` ничего не пишется (склад — scratchpad `w1/a/wa_state.parquet`); потери, QLIKE, λ*, G на целях не считаются и не печатаются, кроме вложения ỹ ≡ 0 (= S-RCK) — разрешено координатором.

## G6 — склад состояний собран, версия и sha кода совпадают
CHECK: `python3 -W ignore -m models_v2.s18.wa_data --info`
EXPECT: код 0; 3124 сессии, v wa-1, sha кода = текущим `wa_filt.py` + `wa_data.py`
EVIDENCE: `scratchpad/w1/a/wa_state.parquet: 3124 сессий 2014-06-02…2026-11-10, v wa-1, код dabff40a82c4`, rc 0 (15:08:52; читатель отказывает при другом sha кода)

## G7 — изоляция: статический скан своих модулей
CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --team A`
EXPECT: `team A: ok`, код 0
EVIDENCE: `team A: ok`, rc 0 (после последней правки кода, 15:08)

## G8 — проверки до счёта (def, syn, perm, pit, nest, walkpit, la, ro)
CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --team A --threads 1 -- python3 -W ignore -m models_v2.s18.wa_chk --all`
EXPECT: код 0; каждая строка шага `ok`; последняя `wa_chk: ok`
EVIDENCE: прогон 15:08:08–15:08:31, rc 0: `def: ok` (3124 сессии, 165 265 баров, по правилу профиля 1060); `syn: ok` (θ̂ [−3,2226; 0,9895; 0,0604; 4,9968; 0,8978] при θ (−3,2; 0,99; 0,06; 5,0; 0,85); κ̂(κ = 0) 0,0036; corr 0,99999; префикс побитно); `perm: ok`; `pit: ok` (порча после 2023-06-15, 2256 сессий, мутация «θ по всему складу» ловится); `nest: ok` (3 месяца); `walkpit: ok` (2021-03-01, 2024-09-02; мутация «пул D+1» ловится); `la: ok`; `wa_chk: ok`. Первый прогон (15:07) — FAIL 2: дата 2022-04-01 не начало месяца окна (заменена на 2022-05-04) и `ro` — правка GATES.md во время прогона; не дефект кода.

## G9 — условие запуска L-A (без целей)
CHECK: `python3 -W ignore -m models_v2.s18.wa_chk --la`
EXPECT: corr(y^dyn, y^stat) < 0,95 и |corr(y^dyn − y^stat, s_d)| < 0,9 — «условие ИСТИННО», код 0
EVIDENCE: `L-A: дней 2198; corr(y^dyn, y^stat) = 0.7075 (< 0,95); corr(y^dyn − y^stat, s_d) = 0.5780 (|·| < 0,9) -> условие ИСТИННО`, rc 0 (15:05 и в составе `--all` 15:08). s_d — величина Y-A (`x1_ya_feat.day_features`, уже логарифм нормированной доли; «ln s_d» карточки — она же).

## G10 — вложение на всех месяцах: ỹ ≡ 0 ⇒ d, t_plus, rv, C, F = rck.parquet побитно
CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --team A --threads 1 -- python3 -W ignore -m models_v2.s18.wa_chk --nest-full`
EXPECT: `nest-full: ok`, `wa_chk: ok`, код 0
EVIDENCE: `nest: месяцев 106, ỹ ≡ 0`; `nest-full: ok`; `wa_chk: ok`, rc 0 (15:08:31–15:08:40): d, t_plus, rv, C, F = rck.parquet побитно на 2198 строках.

## G11 — каталог выходов пуст до регистрации
CHECK: `python3 /private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/a/wa_stage_a_chk.py --out-only`
EXPECT: `G11 ok` — в `data/regen/harj_struct/W1/A/` нет файлов (каталог отсутствует или пуст), код 0
EVIDENCE: `G11 ok`, rc 0 (15:08:52)

# Стадии Г–Д — счёт после «зарегистрировано» (сообщение координатора; гейты записаны 15:21 по `date`, после счёта — ручной порядок: команды выполнены по порядку карточки, EVIDENCE — их выводы)

## G12 — склад в W1/A = проверенному складу scratchpad
CHECK: `PYTHONPATH=<корень> python3 -W ignore scratchpad/w1/a/same_store.py`
EXPECT: `склад W1/A = scratchpad побитно: True`, код 0
EVIDENCE: `склад W1/A = scratchpad побитно: True (3124 × 34)`, rc 0 (15:18)

## G13 — три ряда записаны, единый оценщик, `--check` только читает
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --check A`; `python3 -W ignore -m models_v2.s18.w1_reg --check A`
EXPECT: `W1 eval --check: ok`, `check A ok`, коды 0
EVIDENCE: проходы 15:19:03–15:19:35 (по 9–10 с, `w1_queue`, 1 поток), `W1-A1/A1a/A1b.parquet` по 2198 строк; `w1_eval --team A` rc 0 (таблицы EVAL_*); `--check`: H-A1 Δ −0,2901 %, H-A2 Δ −0,4976 %, p Холма N 1, `W1 eval --check: ok`, rc 0; `check A ok: N 933 / N_wide 3571`, rc 0 (15:20:28). Коды возврата проходов сняты через `| tail` — отступление; успех подтверждён наличием parquet и `w1_eval`.
