# GATES — лист Р8-K1 (архитектор), дивидендный календарь как вход прогноза

Рабочий каталог: `docs/otchety/gl3v/T4/K1/` (копия `PhD_Vol_trading_gl3v`, ветка `gl3-v`, HEAD `9ebf97bc5`). Команды — из корня копии, потоки 2 (`OMP_NUM_THREADS=2`).

↺ — что: файл гейтов записан после первых диагностических прогонов (`inv.py`, `mech.py --nperm 2`), а не до них (`polnota.md` А1). Гейты покрывают все требования задания; EVIDENCE — из перезапуска команд после записи файла. · откат: нет (диагностика только читает). (01.12)

- **G1. Инвентарь данных** (бумага × год 2015–2025, источники, PIT, сверка с ценой).
  CHECK: `python3 -W ignore docs/otchety/gl3v/T4/K1/diag/inv.py | grep -E '"(usable_2017_2021|events_dev_gap|unmatched_n)"'`
  EXPECT: `"usable_2017_2021": 126`, `"events_dev_gap": 171`, `"unmatched_n": 64`
  EVIDENCE: `"usable_2017_2021": 126,` · `"events_dev_gap": 171,` · `"unmatched_n": 64,` (rc 0, 01.12 01:59)

- **G2. Механизм и потолок по h и моделям** (вклад строк гэпа в М17, K1, оракулы, контроли).
  CHECK: `python3 -W ignore docs/otchety/gl3v/T4/K1/diag/mech.py --nperm 1 | grep -E "^(1|5|22) Гибрид base"`
  EXPECT: h1 base 0.2634, K1v 11.87, ORy 12.12; h5 base 0.3609, K1v 7.05, ORy 7.28; h22 base 0.4958, K1v 4.39, ORy 4.58
  EVIDENCE: `1 Гибрид base 0.2634 {… 'K1v': 11.87, 'ORon': 12.04, 'ORy': 12.12, 'K1p': -2.75, 'K1m1': -2.96, 'K1p1': -2.49, 'K1b10': 11.87, 'K1c': 11.96} c*=0.75` · `5 Гибрид base 0.3609 {… 'K1v': 7.05, 'ORon': 7.18, 'ORy': 7.28 …}` · `22 Гибрид base 0.4958 {… 'K1v': 4.39, 'ORon': 4.52, 'ORy': 4.58, … 'K1b10': 3.39 …}` (rc 0)

- **G3. Контроли хуже базы во всех 16 рядах** (K1p, K1m1, K1p1 — 48 строк `MECH.csv`; к2 и кT — p = 1/20).
  CHECK: `awk -F, '($3=="K1p"||$3=="K1m1"||$3=="K1p1") && $6<0' docs/otchety/gl3v/T4/K1/MECH.csv | wc -l; awk -F, 'NR>1 && $7==0.05 && $10==0.05' docs/otchety/gl3v/T4/K1/MECH_PERM.csv | wc -l`
  EXPECT: `48` и `16`
  EVIDENCE: `48` · `16` (rc 0)

- **G4. Строгое прочтение Д8** (без 7 событий «только агрегаторы») и единицы VTBR.
  CHECK: `python3 -W ignore docs/otchety/gl3v/T4/K1/diag/strict.py | grep -E "Гибрид +171"`
  EXPECT: h1 10.98, h5 6.51, h22 4.08 (K1s, гибрид)
  EVIDENCE: `3 1 Гибрид 171 164 11.865888 10.982900 118` · `9 5 Гибрид 171 164 7.045459 6.514798 118` · `14 22 Гибрид 171 164 4.394468 4.075627 117` (последний столбец — строк t⁺ = гэп строгого набора; rc 0)

- **G5. Уровень после K1 — ниже MDE** (`lvl.py`, перекалибровка s·F⁰ + g²).
  CHECK: `python3 -W ignore docs/otchety/gl3v/T4/K1/diag/lvl.py | grep -E " Гибрид "`
  EXPECT: прирост после K1v у гибрида < MDE: h1 < 1,63, h5 < 0,91, h22 < 1,47
  EVIDENCE: `3 1 Гибрид … 0.064460` · `9 5 Гибрид … 0.351625` · `14 22 Гибрид … 0.400222` (rc 0)

- **G6. Документы листа**: `ARH_K1.md` (разд. 1–6), `K1_CARD.md` (разд. 0–9).
  CHECK: `grep -c "^## " docs/otchety/gl3v/T4/K1/ARH_K1.md docs/otchety/gl3v/T4/K1/K1_CARD.md`
  EXPECT: `ARH_K1.md:7`, `K1_CARD.md:10`
  EVIDENCE: `docs/otchety/gl3v/T4/K1/ARH_K1.md:7` · `docs/otchety/gl3v/T4/K1/K1_CARD.md:10` (rc 0)

- **G7. Граница чтения**: диагностика не читает full, бары ≥ 2022 и свод с реестром ≥ 2026-03-02.
  CHECK: `grep -nE '"full"|bars_all\(t, "full"|SVOD_READ_END = ' docs/otchety/gl3v/T4/K1/diag/*.py`
  EXPECT: одна строка — `k1lib.py: SVOD_READ_END = pd.Timestamp("2026-03-02")`; вызовов с `"full"` нет
  EVIDENCE: `docs/otchety/gl3v/T4/K1/diag/k1lib.py:25:SVOD_READ_END = pd.Timestamp("2026-03-02")  # …` (одна строка, rc 0). Оговорка: `stat.series.version_frames(v, "dev")` калибрует КЛ по закрытым парам с t⁺ из панели full (как в выпуске FIX) — это путь самого выпуска, не чтение целей full диагностикой.

- **G8. Запись только в своё владение** — ручной гейт: в копии параллельно работают другие листы волны 8, поэтому `git status` по всему дереву не различает авторов. Проверка — список файлов листа.
  CHECK: `ls docs/otchety/gl3v/T4/K1 docs/otchety/gl3v/T4/K1/diag`
  EXPECT: только `ARH_K1.md, K1_CARD.md, GATES_K1.md, INV*.{csv,json}, MECH*.csv, diag/{k1lib,inv,mech,lvl,strict,probe}.py`
  EVIDENCE: `ARH_K1.md diag GATES_K1.md INV_EVENTS_DEV.csv INV_SOURCES.csv INV_TICK.csv INV_UNMATCHED_DEV.csv INV.json K1_CARD.md MECH_GAPROWS.csv MECH_LVL.csv MECH_PERM.csv MECH_POST.csv MECH_STRICT.csv MECH.csv` · `diag: inv.py k1lib.py lvl.py mech.py probe.py strict.py` (rc 0, 01.12 01:59). Вне `T4/K1/` лист файлов не создавал и не правил: боевой код, реестр, ряды, FIX не тронуты. Запись — только Python-скриптами `diag/*.py --write` в `T4/K1/` и инструментами Write/Edit.

Реестр: закрыто 8 из 8 (G8 — ручной, с причиной).
