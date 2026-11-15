# W1 команда E — гейты стадии А (карточка и манифест, без счёта)

Записано до первой правки карточки: 15.11.2026 14:49 по `date`; EVIDENCE — прогон 14:53:42. Проверочный скрипт — `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/e/stage_a_chk.py` (только чтение; ниже `…/` — этот каталог). Гейты стадий В–Д будут дописаны ниже после «зарегистрировано».

Реестр: закрыто 4 из 4.

- **G1 — новизна адресно, все ссылки карточки существуют.**
  CHECK: `python3 -I …/stage_a_chk.py paths`
  EXPECT: `G1 ok: N путей, 0 отсутствует` (N ≥ 15), rc 0
  EVIDENCE: `G1 ok: 34 путей, 0 отсутствует`, rc 0
- **G2 — карточка не длиннее 2 страниц и содержит все обязательные разделы** (гипотеза, формула, входы, часть гибрида, отличие, мера, обучение, главная абляция, контроль разрушения, критерии, риски, оценка счёта).
  CHECK: `python3 -I …/stage_a_chk.py card`
  EXPECT: `G2 ok: строк ≤ 130, разделов 12 из 12` (раздел «Входы» добавлен в перечень до заполнения EVIDENCE), rc 0
  EVIDENCE: `G2 ok: строк 59 (≤ 130), разделов 12 из 12`, rc 0
- **G3 — манифест `REG.json`:** team = E; card_sha256 = sha256 CARD.md; ровно один ряд «кандидат на проверку (Ж-274)» (W1-E1), остальные — «контроль (не кандидат)»; id уникальны; у каждого ряда непустые name, formula, params.
  CHECK: `python3 -I …/stage_a_chk.py reg`
  EXPECT: `G3 ok: кандидатов 1, контролей 2, sha совпадает`, rc 0
  EVIDENCE: `G3 ok: кандидатов 1, контролей 2, sha совпадает`, rc 0 (sha256 CARD.md `a8579202b3fb0cae3e194450355b95ddd217ab8e10d06b7d69588220a7ec03bb`)
- **G4 — до регистрации ничего не посчитано:** нет `models_v2/s18/we_*.py`, каталог `data/regen/harj_struct/W1/E/` пуст или отсутствует. CHECKPOINT, ALL_TRIALS, STATUS, журнал этой работой не открывались на запись (ручная часть).
  CHECK: `python3 -I …/stage_a_chk.py nocalc`
  EXPECT: `G4 ok: we_*.py 0, выходов 0`, rc 0
  EVIDENCE: `G4 ok: we_*.py 0, выходов 0`, rc 0

## Стадия В–Г до регистрации (сообщение координатора: реализация и проверки до расчёта; склад — в scratchpad `w1/e/store`)
Записано 15.11.2026 15:12 по `date`, до прогона `--all`.

- **G5 — склад меры собран, версия `we-data-1`, sha кода и входов в манифесте.**
  CHECK: `python3 -W ignore -m models_v2.s18.we_data --write`
  EXPECT: `записано 3124 сессий`, rc 0
  EVIDENCE: `we_data: записано 3124 сессий в …/scratchpad/w1/e/store; ρ конечна 3104, s конечна 2834, s_rot конечна 2834`, rc 0 (21 с CPU); актуальность склада — `store: ok` в G7.
- **G6 — изоляция команды E (статический скан).**
  CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --team E`
  EXPECT: `team E: ok`, rc 0
  EVIDENCE: `team E: ok`, rc 0 (15:13:43, после последней правки кода)
- **G7 — все проверки до расчёта** (даты и sha пакета, цель и масштаб, склад, экран дубля, корректность контроля, PIT склада на реальном пути, вложение δ = 0 = S-RCK побитно, положительность и градиент, PIT прохода и известный ответ на синтетике, изоляция, QLIKE, только чтение).
  CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --team E -- python3 -W ignore -m models_v2.s18.we_chk --all`
  EXPECT: `we_chk: ok (11 проверок)`, rc 0
  EVIDENCE: `we_chk: ok (11 проверок)`, rc 0; очередь: `15.11.2026 15:13:27 E слот 1 конец rc 0 … we_chk --all`; лог `…/scratchpad/w1/e/chk_all.log` (dates, store, screen, ctrl, pit_data, nest, pos, pit_walk, known, iso, qlike — ok; «только чтение: … равны: True»).
- **G8 — манифест принимается регистратором (сухой прогон).**
  CHECK: `python3 -W ignore -m models_v2.s18.w1_reg --dry-run E`
  EXPECT: `… боевые файлы не тронуты: True -> ok`, rc 0
  EVIDENCE: `сухой прогон E: 10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok`, rc 0 (после добавления полей role в REG.json).

## Стадии Г–Д после «зарегистрировано» (ключ `S.W1.E.registered`, N 933)
Записано 15.11.2026 15:36 по `date`; EVIDENCE — 15:37. Реестр гейтов: закрыто 11 из 11.

- **G9 — склад пересобран в `data/regen/harj_struct/W1/E/store/` (подкаталог по указанию координатора) и равен складу scratchpad.**
  CHECK: `python3 -W ignore -m models_v2.s18.we_data --write --out data/regen/harj_struct/W1/E/store`; сверка — `python3 -W ignore …/scratchpad/w1/e/cmp_store.py`
  EXPECT: `записано 3124 сессий`; `… побитно: True`, rc 0
  EVIDENCE: `we_data: записано 3124 сессий в data/regen/harj_struct/W1/E/store; ρ конечна 3104, s конечна 2834, s_rot конечна 2834`; `склад в W1/E/store = склад scratchpad побитно: True`, rc 0
- **G10 — три ряда посчитаны через очередь; d, t_plus, rv = rck побитно; F > 0 и конечен.**
  CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --team E -- python3 -W ignore -m models_v2.s18.we_walk --run VAR` (we1, we1a, we1b); `python3 -W ignore …/scratchpad/w1/e/desc_out.py`
  EXPECT: rc 0 у трёх; `d,t_plus,rv = rck побитно True; F>0 конечен True` у трёх
  EVIDENCE: `we1 rc=0`, `we1a rc=0`, `we1b rc=0` (журнал очереди 15:36:45–15:36:54); desc_out: True / True у W1-E1, W1-E1a, W1-E1b
- **G11 — предварительная таблица единым оценщиком; проверка оценщика только читает.**
  CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --team E`; `python3 -W ignore -m models_v2.s18.w1_eval --check E`
  EXPECT: `таблицы записаны … статус «посчитано, предварительно»`; `W1 eval --check: ok`, rc 0
  EVIDENCE: обе строки получены, rc 0; H-E1 Δ +0,1917 %, H-E2 Δ +0,1282 %, p Холма 1.
