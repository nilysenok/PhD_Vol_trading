# UE, задание К-А — гейты (due_rule.py, due_reg.py)

Записано до кода 23.11.2026 15:1x MSK по `date`. Формат `"v": "due-gates-ka-1"`. Карточка — `UE/CARD.md` разд. 2–4, 9, 11; план — `UE/STAT_PLAN.md` разд. 4.
Обозначения: `$R` = `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`; `$K` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/ka/ka_check.py`. Команды — из `$R`, с `PYTHONPATH=.`: `PYTHONPATH=. python3 -W ignore $K G<n>`.
Реальные ряды UE не считались и не пишутся: `due_rule --run` и `due_reg --write` не запускались; проверки — на синтетике (кадр `mkframe`, W0w seed 49305 для `--check`) и чтение sha / длин архивных входов.

## G1 — изоляция и размер
CHECK: `PYTHONPATH=. python3 -W ignore $K G1`
EXPECT: `G1 ok` — `due_rule`, `due_reg` не импортируют `due_syn*`, `due_eval*`, `due_doc`, `dre_dx*`, `dre_orc*`, `drg_syn*`, `drg_eval*`; `wdr_walk`, `wk_syn` — не на верхнем уровне; каждый файл ≤ 500 строк; точка входа под `__main__`
EVIDENCE: 15:15 — due_rule.py 372 строки, due_reg.py 131; `G1 ok`

## G2 — известный ответ x_d (≥ 70 дат, вручную): RV_d = den → 0; RV_d < den → 0; нет пары; NaN; DRe > W9 и DRe < W9; den — прогнозы пары сессии, не строки
CHECK: `PYTHONPATH=. python3 -W ignore $K G2`
EXPECT: `G2 ok` — 72 даты, независимый цикл (пара по равенству t⁺ = d) = `xd`: k, NaN-маска и x до 1e-15; строки 0, 21 (дыра календаря), 71 (RV пары NaN) — NaN; den[41] = max(W9_k, DRe_k) при k ≠ i
EVIDENCE: 15:15 — «число конечных x 69, нулей 46», `G2 ok`

## G3 — z и обрезка на 3 месяцах вручную (без центрирования, только верхняя обрезка, диапазон пула)
CHECK: `PYTHONPATH=. python3 -W ignore $K G3`
EXPECT: `G3 ok` — три случая (без обрезки; выброс 10 при cap = m + 4 s; R выше max_T x при cap выше max_T x) = чистый python до 1e-12; z ≥ 0; zR = zmax там, где диапазон пула связывает; s = 0 → s = 0, z = 0; low_would_bind True при m − 4 s > 0
EVIDENCE: 15:16 — `G3 ok` (строки печати: m 0.6753 s 0.5929 cap 3.0470 zmax 4.1013 / m 0.1667 … / m 0.2110 …)

## G4 — KKT своей формулой (не `fit_point`): β̂ > 0 → |f′| ≤ 1e-12; β̂ = 0 → f′(0) ≥ −1e-12; то же для ĉ; c ≥ 0 и β ≥ 0 действуют
CHECK: `PYTHONPATH=. python3 -W ignore $K G4`
EXPECT: `G4 ok` — три мира (U растёт, падает, нейтрален по z), f′ = mean[z(1 − U e^{−bz})] + 2·0,25·b
EVIDENCE: 15:16 — β̂ 0,2062 при f′ −9,3e-13; ĉ 0,1724 при f′ 2,8e-17; отрицательные ⇒ 0,0 при f′ ≥ 0; `G4 ok`

## G5 — побитность копий и вложения; β̂ > 0 действительно возникает; неактивные месяцы
CHECK: `PYTHONPATH=. python3 -W ignore $K G5`
EXPECT: `G5 ok` — на кадре 1500 дат: `series_bad` пуст; повышений UE-x > 50 и UE-c > 50; β̂ = 0 → UE-x = UE-k = RG побитно; ĉ = 0 → UE-c = RG; x ≡ 0 → UE-x = UE-k = RG; пустой пул → все три = RG; пул < 630 → RG, coef NaN; два вызова побитно равны
EVIDENCE: 15:16 — «активных строк 850, повышений UE-x 361, UE-c 850, cap 307, месяцев β̂ > 0: 40», первая активная строка 650 при n_pool 650; `G5 ok`

## G6 — PIT и сторож пула
CHECK: `PYTHONPATH=. python3 -W ignore $K G6`
EXPECT: `G6 ok` — порча rv (t⁺ > d*), W9, DRe, RG строк d > d* не меняет F, x, coef трёх рядов на строках d ≤ d* побитно (и меняет будущие); порча RV_d* меняет x строки d* и не меняет более ранние; пул «закрыто + 1» — SystemExit
EVIDENCE: 15:16 — «строки 0…1100 совпадают побитно», «x[s] 0.00000 -> 1.28569», «сторож: пул содержит пару с t⁺ > D — отказ»; `G6 ok`

## G7 — UE-k, UE-c и сверка `series_bad` ловит порчу
CHECK: `PYTHONPATH=. python3 -W ignore $K G7`
EXPECT: `G7 ok` — UE-k = RG побитно вне повышений, = min(UE-x, max(W9, DRe)) на повышениях, coef и z = UE-x побитно, src «cap» только где UE-x > max; UE-c без повышений на строках без x и в неактивных месяцах; пять мутаций ряда (1 ulp, UE-k без повышения, src, rv, x) и RG не копия — пойманы
EVIDENCE: 15:16 — «повышений x 361, под потолком 307, UE-c 850», пять «мутация … поймана», «RG не копия: … отказ»; `G7 ok`

## G8 — отказ до записи, атомарность, повторная запись
CHECK: `PYTHONPATH=. python3 -W ignore $K G8`
EXPECT: `G8 ok` — без ADMIT / без ключа → отказ, каталога выходов нет; честная запись — три файла + `UE_SERIES.json`, нет `.tmp`; повтор — no-op; подмена одного ряда → отказ и ни один файл не изменён; один ряд есть (иной), двух нет → ничего не создано; NaN в RV → отказ до записи
EVIDENCE: 15:16 — а)–ж) все отказы напечатаны, `G8 ok`

## G9 — `--check` только читает
CHECK: `PYTHONPATH=. python3 -W ignore $K G9; python3 -W ignore -m models_v2.s18.due_rule --check; shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv`
EXPECT: `G9 ok`; CLI rc 0 «OK»; sha CHECKPOINT `92aebbc8…cb89a`, ALL_TRIALS `2acba7ec…08d5` до и после равны; подмена записанного ряда — «файл ≠ пересчёту»
EVIDENCE: 15:17 — `G9 ok`; CLI rc 0, «OK: x, ряды UE-x/UE-c/UE-k, вложения; файлы не тронуты» (синтетика W0w seed 49305: два build побитно равны, вложения ок); sha до и после совпали с EXPECT

## G10 — `due_reg`: строки, ключ, N, отказы до записи
CHECK: `PYTHONPATH=. python3 -W ignore $K G10; python3 -W ignore -m models_v2.s18.due_reg --dry-run`
EXPECT: `G10 ok` — на копии реальных CHECKPOINT / ALL_TRIALS: n 1101, n_base 1098, n_wide 3959, n_wide_base 3953, rows 3; отказы: роли, id, card_sha256, пустое поле, файлы выходов, ключ есть, формат, нет `S.RG.registered`, n ≠ 1098, ключ `*.registered` позже RG, id уже в реестре; запись без ADMIT — отказ, файлы не тронуты; честная запись: +3 строки, остальные ключи побитно, `require` проходит. Реальный `--dry-run` — отказ «нет REG.json» (REG.json пишет К-Б), rc 1
EVIDENCE: 15:17 — `G10 ok` (11 «отказ ок»); реальный dry-run: «нет или кривой REG.json … регистрация отказана», rc 1; боевые файлы не тронуты (sha совпали)

## G11 — `load` на реальных входах (чтение sha и длин, UE не считается)
CHECK: `PYTHONPATH=. python3 -W ignore $K G11`
EXPECT: `G11 ok` — sha пяти входов = карточке, d, t⁺ (и rv) W9, DRe, RG-e = rck побитно, RG-e = `drg_rule.switch(метка, DRe, W9)` побитно, 2198 строк; строки без пары сессии — ровно 2018-01-03 и 2022-04-29
EVIDENCE: 15:17 — «load: n 2198 …», «строки без пары сессии: [2018-01-03, 2022-04-29]», `G11 ok`

## G12 — компиляция, ничего чужого не создано
CHECK: `python3 -m py_compile models_v2/s18/due_rule.py models_v2/s18/due_reg.py; git status --short | grep -E "due_|UE/(FREEZE|ADMIT|REG)|data/regen/harj_struct/DRE/UE"`
EXPECT: rc 0; нет `FREEZE.json`, `ADMIT.*`, `REG.json`, `data/regen/harj_struct/DRE/UE/`; новые файлы — только `due_rule.py`, `due_reg.py`, `GATES_KA.md` (каталог `UE/` целиком не отслеживается — файлы других авторов не мои)
EVIDENCE: 15:17 — py_compile rc 0; `ls docs/otchety/harj_struct/DRE/UE` = CARD, GATES_C, SEEDS, STAT_PLAN (+ GATES_KA); `data/regen/harj_struct/DRE/` = только RG

## G13 — календарный факт рамки для `real_bad` (без RV и без UE)
CHECK: `PYTHONPATH=. python3 -W ignore <scratchpad>/ka/cal12.py` (только d, t⁺ rck и `pool_of`)
EXPECT: 75 активных месяцев, первый 2020-08-03, активных строк 1549 (минус 2022-04-29 = 1548)
EVIDENCE: 15:18 — «активных месяцев 75 первый 2020-08-03 активных строк 1549 минус 2022-04-29 = 1548», «рамка ок»

Закрыто 13 из 13: полный перезапуск `ka_check.py G1…G11`, `cal12.py`, `due_rule --check` (rc 0), py_compile (rc 0) — 15:18, все зелёные; sha CHECKPOINT и ALL_TRIALS не менялись.
