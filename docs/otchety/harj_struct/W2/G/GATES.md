# GATES — W2 / команда G (проверка W1-A: порядок баров × перенос через ночь), исследователь-разработчик G — записаны 16.11.2026 02:35 по `date`, до карточки

Задание: `docs/zadaniya/2026-11-16_w2_team.md` (X = G), пакеты W2 и W1, блоки Ж-275, Ж-276; план `docs/otchety/harj_struct/W2/W2_STAT_PLAN.md` (02:31). До «зарегистрировано»: в `data/regen/harj_struct/W2/G/` ничего не пишется; потери, QLIKE, λ, G на целях t⁺ D_M не считаются. Скрипты гейтов — scratchpad `w2/g/`.

# Стадия А — карточка и манифест

## G1 — карточка есть, ≤ 12 000 символов, все разделы
CHECK: `python3 <scratchpad>/w2/g/wg_stage_a_chk.py`
EXPECT: `G1 ok`: разделы «Гипотеза», «Гибрид», «Формула», «Отличие», «Входы», «Обучение», «Ряды», «Перестановки», «Условие запуска», «Критерии», «Проверки», «Риски», «Счёт»
EVIDENCE: `G1 ok 10379 символов, 14 разделов`, rc 0 (02:37:55)

## G2 — каждый путь из карточки существует
CHECK: тот же скрипт
EXPECT: `G2 ok N путей` (N ≥ 12), отсутствующих нет
EVIDENCE: `G2 ok 15 путей`, rc 0 (02:37:55; первый прогон 02:37:45 — FAIL 10 путей, в «Отличие» добавлены полные пути W1-A)

## G3 — манифест: sha карточки, роли и клетки по плану W2 разд. 2
CHECK: тот же скрипт
EXPECT: `G3 ok`: team G, card_sha256 = sha CARD.md, `factors` из двух имён, ровно один main (cell 11), один abl (cell 00), по одному fac (10, 01), ctrl без cell, rows ≤ 10, обязательные поля непусты
EVIDENCE: `G3 ok sha 249409ab99f1, строк 7`, rc 0 (02:37:55). После поправки плана W2 (02:52: `kind`, `ablx`) EXPECT изменён: abl = cell 01 `off`, ровно одна ablx `retrain` без cell, fac — 10 и 00. Повтор 02:58:07: `G3 ok sha ce2367de8d88, строк 7`, rc 0.

## G4 — регистратор W2 принимает манифест на копиях
CHECK: `python3 -W ignore -m models_v2.s18.w1_reg --wave W2 --dry-run G`
EXPECT: код 0, без FAIL, N по плану (после поправки 02:52 — 981 / 3667); боевые файлы не тронуты
EVIDENCE: 02:58:07 rc 0: `сухой прогон G: строк 7; n_base 933, n_wide_base 3571 -> N 981, N_wide 3667`; `10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok`. Прежние попытки: 02:57:57 rc 0 (до правки строки карточки со временем); координатор — отказ «нет ablx и kind у abl»; 02:37:55 rc 1 `W2_STAT_PLAN.md: нет строки W2-N: …` (инфраструктура: строки N в плане ещё нет; поле `cell` в REG.json — ❓ инженеру по плану разд. 12). Не моя часть; повторить после поправки плана.

## G5 — до регистрации каталог выходов пуст
CHECK: `python3 <scratchpad>/w2/g/wg_stage_a_chk.py --out-only`
EXPECT: `G5 ok` (`data/regen/harj_struct/W2/G/` нет или пуст)
EVIDENCE: `G5 ok`, rc 0 (02:37:45)

# Стадия В — реализация и проверки до счёта (без целей t⁺)

## G6 — склад признаков клеток собран в scratchpad, версия и sha кода
CHECK: `python3 -W ignore -m models_v2.s18.wg_data --info`
EXPECT: код 0; 3124 сессии, v wg-1, sha кода = текущим `wa_filt.py` + `wa_data.py` + `wg_filt.py` + `wg_data.py`, sha склада W1-A в метаданных = d2f65272…
EVIDENCE: склад собран `w1_queue run --wave W2 --team G -- … wg_data --write-scratch` 02:39:44–02:40:26, rc 0; `--info` 02:40: `scratchpad/w2/g/wg_state.parquet: 3124 сессий 2014-06-02…2026-11-10, v wg-1, код f3f35d24ab04, склад W1-A d2f65272faab, j 0`, rc 0 (EXPECT уточнён: sha кода — четыре модуля, как в `code_sha`). Первый вызов очереди без `--wave W2` — отказ очереди rc 3 (02:39:44).

## G7 — изоляция: статический скан своих модулей
CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --wave W2 --team G`
EXPECT: `team G: ok`, код 0
EVIDENCE: `team G: ok`, rc 0 (02:45:17, после последней правки `wg_perm.py`; прогон 02:45:10 — 1 нарушение `wg_perm.py:46 запись вне своих путей: tmp`, путь каталога перестановок задан литералом `W2/G`)

## G8 — проверки до счёта (def, known, perm, reset, pit, refit, la, ro)
CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --wave W2 --team G --threads 1 -- python3 -W ignore -m models_v2.s18.wg_chk --all`
EXPECT: код 0; каждая строка шага `ok`; последняя `wg_chk: ok`
EVIDENCE: прогон 02:41:53–02:42:43, rc 0: `def: ok` (3124 сессии, 165 265 баров, 67 колонок склада = боевому пути, θ (а) = W1-A, c11 = dyn W1-A побитно по 9 годам); `known: ok` (κ = 0, φ_N = 0, тождественная перестановка — побитно; |L¹¹ − ист.| 0; corr(L¹⁰, ист.) 0,99797, corr(L⁰¹, ист.) 0,90776; fit_fixed({}) = wa_filt.fit побитно); `perm: ok` (мутация «между днями» ловится); `reset: ok` (мутация «сброс только по seg» ловится); `pit: ok` (порча после 2023-06-15, 2256 сессий, 7 клеток; мутация «переобучение по всему складу» ловится); `refit: ok`; `la: ok`; `wg_chk: ok` (ro: архивы, W1, свои каталоги до/после равны; журнал очереди исключён). Модули `wg_chk.py`, `wg_filt.py`, `wg_data.py` после прогона не менялись. В CHECK добавлен `--wave W2` (очередь без него отказывает).

## G9 — условие запуска L-G (без целей) напечатано
CHECK: `python3 -W ignore -m models_v2.s18.wg_chk --la`
EXPECT: код 0; строка `L-G: … -> условие ИСТИННО|ЛОЖНО` (вердикт фиксируется как есть)
EVIDENCE: в составе `--all` (02:42): `L-G: дней 2198; corr(y11, y01) = 0.6831; corr(y10, y00) = 0.7238; corr(y11, y10) = 0.9777 (все < 0,999) -> условие ИСТИННО`, rc 0. Справочно: corr(y, y11): c10 0,978, c01 0,683, c00 0,676, r01 0,719, r10 0,950, r00 0,615; AC1 y: c11 0,132, c01 0,100, r01 0,131.

## G10 — невырожденность переобученных контролей по параметрам (без целей)
CHECK: `python3 -W ignore -m models_v2.s18.wg_chk --refit`
EXPECT: код 0; по рядам W2-G1d/e/f и годам 2018–2026 печать θ и флага «граница»; правило карточки применено механически
EVIDENCE: в составе `--all` (02:42), rc 0: все свободные параметры внутри области во всех 9 годах — W2-G1d, W2-G1e, W2-G1f «невырожден по параметрам». Факты: r01 φ_N 0,84–0,98 (выше θ_dyn 0,76–0,90), κ 0,042–0,058; r10 φ 0,981–0,989, κ 0,100–0,149; r00 κ 0,072–0,114.

## G11 — каталог выходов пуст после стадии В
CHECK: `python3 <scratchpad>/w2/g/wg_stage_a_chk.py --out-only --b`
EXPECT: `G11 ok`
EVIDENCE: `G11 ok`, rc 0 (02:45:10). Отказы до регистрации проверены тем же прогоном: `wg_walk --run`, `wg_perm`, `wg_dec`, `wg_data --write` — «нет в реестре ALL_TRIALS.csv — счёт отказан», rc 1.

# Стадии Г–Д — после «зарегистрировано» (гейты записаны 02:46 по `date`, до счёта)

## G12 — склад G в W2/G = проверенному складу scratchpad
CHECK: `python3 <scratchpad>/w2/g/same_store.py`
EXPECT: данные 3124 × 67 побитно, θ и fit в метаданных равны; код 0
EVIDENCE: склад записан `w1_queue … wg_data --write` (03:28–03:28:58), rc 0; сверка 03:29:34: `склад W2/G = scratchpad: данные True (3124 × 67), метаданные равны -> ok`, rc 0. Первая сверка 03:28:58 — FAIL только по `ARROW:schema` (сериализованная схема содержит built_at); ключ исключён из сравнения вместе с built_at.

## G13 — проход G воспроизводит W1-A1 (технический гейт, scratchpad)
CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --wave W2 --team G -- python3 -W ignore -m models_v2.s18.wg_walk --repro`
EXPECT: `repro: клетка 11 проходом G = W1-A1 побитно True`, код 0
EVIDENCE: 03:29:34, rc 0: `repro: клетка 11 проходом G = W1-A1 побитно True ({'d','t_plus','rv','C','F': True}); max |ln F − ln F_W1| 0.00e+00` (части — scratchpad `w2/g/repro_part`).

## G14 — семь рядов записаны (W2-G1 — копия W1-A1)
CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --wave W2 --team G -- python3 -W ignore -m models_v2.s18.wg_walk --run-all`
EXPECT: код 0; 7 parquet по 2198 строк в `data/regen/harj_struct/W2/G/`
EVIDENCE: 03:29:40–03:31:00, rc 0: W2-G1 (копия, sha сверен) и W2-G1a…f записаны, ~11 с на проход. Число строк проверит оценщик (сверка d, t_plus, rv с rck).

## G15 — распределения перестановок полны (а 200 × 2, б 50 × 2)
CHECK: `w1_queue run … wg_perm --set a|b --from … --to …` (порции), затем `python3 -W ignore -m models_v2.s18.wg_dec --print`
EXPECT: в строках perm пометка «полно» у c01, c00, r01, r00; j = 0 = зарегистрированный ряд побитно (иначе отказ)
EVIDENCE: три процесса `w1_queue … wg_perm` 03:31–04:09, все rc 0 (`записано рядов: 200`, `200`, `100`); в `perm/` 200 c00, 200 c01, 50 r00, 50 r01. `wg_dec --write` 04:09 rc 0 — все четыре распределения «полно»; сверка j = 0 = W2-G1c/a/d/f побитно и W2-G1 = W1-A1 побитно встроена в `wg_dec.load` (отказ при расхождении) — прошла. CHECK уточнён: вместо `--print` — `--write`.

## G16 — единый оценщик
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --wave W2 --team G`; `python3 -W ignore -m models_v2.s18.w1_eval --wave W2 --check G`
EXPECT: коды 0; таблицы EVAL_* в W2/G; `--check` ok
EVIDENCE: 03:43:52–03:44:04: `W2 G: таблицы записаны (EVAL_TABLE, STATS, YEARS, CHANGE, BLOCKS, FACTORIAL), статус «посчитано, предварительно»`, rc 0; `--check G`: `G: N 981 / 3667; H-G1 Δ -0.5626 %, p Холма N 1 …; H-G2 Δ -0.4976 % …`, `W2 eval --check: ok`, rc 0. Первый прогон 03:31:27 rc 1 (`abl W2-G1c: клетка '01' (допустимо только 00)`); решение координатора — вариант 1, статистик поправил оценщик в 03:35, регистрация не менялась.

## G17 — разложение и p_perm записаны, `--check` только читает
CHECK: `python3 -W ignore -m models_v2.s18.wg_dec --write`; `python3 -W ignore -m models_v2.s18.wg_dec --check`
EXPECT: коды 0; тождество разложения в двух путях (допуск 1e-12); `wg_dec --check: ok`
EVIDENCE: 04:09:04, `--write` rc 0 (тождество проверяется до записи: путь A и путь B, Σ = −0,497554101551 % = Δ(11 к S-RCK)); `wg_dec --check: ok`, rc 0. Повторный `w1_eval --wave W2 --check G` 04:09:15 — ok, rc 0.

## G18 — охраняемые файлы не изменены
CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --wave W2 --compare --file <scratchpad>/w2/g/guard_before.json` (снимок 03:27:57)
EXPECT: код 0, различий нет
EVIDENCE: pending — 04:09 rc 1, изменены: `W1/.slots/slot0–3.lock`, `W1/queue.log` (очередь), `harj_x1/ALL_TRIALS.csv`, `harj_x1/CHECKPOINT.json` (регистрации координатора), `w1_eval_cfg.py`, `w1_eval_syn.py`, `w1_reg_dry.py` (правки статистика и инженера после 03:27, в т. ч. правка оценщика 03:35). Файлов W1/A, R, RD, X1, W5, модулей r_/cm_/wa_ в списке нет; мои модули пишут только в `W2/G` (скан `team G: ok`). Различия — от других писателей; гейт не закрыт по букве EXPECT, сверка — снимком координатора.

## ABANDON
(нет)

## Реестр
закрыто 17 из 18 (G1–G17); ABANDON: 0; pending: 1 (G18 — снимок охраняемых файлов отличается из-за других писателей; нужна сверка снимком координатора)
