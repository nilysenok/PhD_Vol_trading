# UE, задание К-Б — гейты (due_syn.py, due_syn_chk.py, due_syn_pre.py, REG.json)

Записано до кода 23.11.2026 15:2x MSK по `date`; EVIDENCE — 15:5x. Формат `"v": "due-gates-kb-1"`. Карточка — `UE/CARD.md` разд. 7–9, 11; seeds — `UE/SEEDS.md`.
Команды — из корня репозитория с `PYTHONPATH=.`, `python3 -W ignore`. Реальная RV не считается; `--freeze`, `--admit` не запускались; боевых `FREEZE.json`, `ADMIT.*` нет.

## G1 — изоляция, размер, компиляция
CHECK: `wc -l models_v2/s18/due_syn*.py; python3 -m py_compile models_v2/s18/due_syn.py models_v2/s18/due_syn_chk.py models_v2/s18/due_syn_pre.py`
EXPECT: каждый файл ≤ 500 строк; rc 0; точка входа CLI под `__main__`
EVIDENCE: due_syn.py 239, due_syn_chk.py 205, due_syn_pre.py 351 строк; py_compile rc 0 («compiled»); `if __name__ == "__main__"` в chk

## G2 — миры: треугольная генерация (PIT ξ) и согласованность истины с путём выпуска (A-FP)
CHECK: `python3 -W ignore -m models_v2.s18.due_syn_chk --pre` (проверки pit, fix)
EXPECT: изменение ξ_j (j ≥ m) не меняет Y, μ, DRe^gen, RG^gen, x^gen, ℓ строк < m побитно; на каждом мире W0, W-ue, W-rev, W-c: DRe^syn = DRe^gen, метки пути = ℓ, x пути = x^gen (NaN там же), RG^syn = RG^gen — побитно
EVIDENCE: «pit: изменение ξ_j при j ≥ 1000 … True»; `fix [null|ue|rev|c]`: все четыре True; PIT пути на трёх d* — True; мутант «закрыто + 1» отказан; `pit: ok`, `fix: ok`

## G3 — A-RG: возвращение к RG побитно
CHECK: `--pre` (fix, nest) и `--smoke`
EXPECT: в W0, W-ue, W-rev строки без повышения: UE-x = UE-k = RG^syn; UE-c = RG^syn при ĉ = 0 / вне S — побитно; `series_bad` пуст
EVIDENCE: `fix [...]: A-RG: True` (4 мира); nest: β̂ = 0, ĉ = 0, x ≡ 0, пустой пул — True на 2198 строках; smoke: 95 реализаций без провалов A-RG / A-FP / A-F (`smoke: ok`)

## G4 — известный ответ x, z, доли, цены
CHECK: `--pre` (fix); `share` — `due_syn.share`
EXPECT: x на коротком ряду (75 дат) вручную = путь = генератор; z без центрирования, обрезка сверху и по диапазону пула; `share` (знаменатель ≤ 0 → NaN)
EVIDENCE: «fix: известный ответ x … True (конечных 72, нулей 70)»; «fix: z без центрирования … True»; доля в smoke 0,934 = (q̄_RG − q̄_x)/(q̄_RG − q̄_μ) по печатным q̄ (0,133735; 0,127335; 0,126886)

## G5 — сторож seeds
CHECK: `--pre` (seeds)
EXPECT: миры отказывают для 49600…49699 без `admit=True`; режимы pre/smoke/lock-test — только 49300…49399; наборы CFG не пересекаются
EVIDENCE: `seeds: ok` (5 миров × 3 seeds отказаны без флага; w0w с admit=True = `wk_syn.null`)

## G6 — `--pre`: inputs, frame, nest, kkt, fix, pit, seeds, scan, reg — все ok
CHECK: `python3 -W ignore -m models_v2.s18.due_syn_chk --pre`
EXPECT: `pre: ok`, только чтение до и после равно
EVIDENCE: `pre: ok`; «только чтение … равны: True»; ~5 с; KKT наибольшее нарушение 5,0e-13 (допуск 1e-12)

## G7 — `--smoke` (seeds разработки): код условий допуска
CHECK: `python3 -W ignore -m models_v2.s18.due_syn_chk --smoke`
EXPECT: печать A-B8, A-B8w, A-NZ, диагностики; rc 0; ничего не пишет
EVIDENCE: `smoke: ok`; B8 (5) 0,070 %, среднее по 50 0,021 %; доля UE-x 0,934; ~41 с

## G8 — `--lock-test`
CHECK: `python3 -W ignore -m models_v2.s18.due_syn_chk --lock-test`
EXPECT: отказ без FREEZE до замка; при sha ≠ FREEZE до замка; замок до расчёта; повтор отказан; исключение в середине оставляет замок; повторная заморозка отказана; боевых FREEZE / ADMIT.* нет
EVIDENCE: `lock-test: ok`; «замок до расчёта True; боевые FREEZE.json / ADMIT.* существуют: False»; ~3 с

## G9 — REG.json
CHECK: `--pre` (reg)
EXPECT: team UE, роли {UE-x: main, UE-c: ctrl, UE-k: ctrl}, card_sha256 = sha CARD.md, разбор регистратора `w1_reg_w2.rows_roles` ok
EVIDENCE: `reg: ok` (card_sha256 e2965c23…; при правке CARD.md sha в REG.json обновить и сообщить)

## G10 — ничего чужого не создано
CHECK: `ls docs/otchety/harj_struct/DRE/UE data/regen/harj_struct/DRE; shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv`
EXPECT: нет `FREEZE.json`, `ADMIT.*`, каталога выходов UE; sha CHECKPOINT 92aebbc8…, ALL_TRIALS 2acba7ec… не изменились
EVIDENCE: в UE/ нет FREEZE/ADMIT; в `data/regen/harj_struct/DRE/` только RG; sha 92aebbc84da8 / 2acba7ec06b7

Закрыто 10 из 10 (15:5x).
