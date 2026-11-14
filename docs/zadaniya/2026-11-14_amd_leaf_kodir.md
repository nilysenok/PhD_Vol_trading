# AMD (Ж-269 п. 2) — задание кодеру на лист (листы названы в сообщении дирижёра), 14.11.2026 09:08 по date

Ориентир: ~20 мин на лист · ≤ 2 процессов. Токены: порогов нет (Ж-244). Блок владельца: Ж-269 (квитанция 08:39), дословно `docs/zadaniya/2026-11-14_harj_k2t_blok.md` п. 1–2.

## Цель
Реализовать **свои листы** по `docs/otchety/harj_struct/AMD_PLAN.md` (читать целиком разд. 1–9; API — разд. 7.1; «не трогать» — разд. 7.2; лестница и общее — разд. 3; мера — разд. 4; правило отнесения — разд. 5) и гейты своих листов из `docs/otchety/harj_struct/GATES_AMD.md` (CHECK/EXPECT — ровно как там).
- **AMD-1:** `models_v2/s18/amd_guard.py`, `amd_world.py`.
- **AMD-2:** `models_v2/s18/amd_walk.py` (STEPS, `month_fixed`, `choose_tie`, `walk_step`, `--probe STEP r`).
- **AMD-3:** `models_v2/s18/amd_run.py`; выход `data/regen/harj_struct/AMD/reps.parquet`.
- **AMD-4:** `models_v2/s18/amd_tab.py`; `docs/otchety/harj_struct/AMD_LADDER.csv`; L4 = `S_AM_SYN.csv` побитно.
- **AMD-5:** `models_v2/s18/amd_doc.py`; `docs/otchety/harj_struct/AMD_REPORT.md` (первая строка — ответ «что подавляло эффект в прежней К2»; числа только из таблицы).
Файл гейтов листа — `docs/otchety/harj_struct/GATES_AMD_<ЛИСТ>.md` (копия гейтов своего листа с EVIDENCE).

## Жёстко
- **Реальная RV t⁺ не читается** (сторож `amd_guard.install()` первой строкой каждого входа; `am_walk.ctx`, `x1_w3_core.load`, `cm_layers.inputs` не импортировать).
- Не менять: `r_loss.py`, `r_walk.py`, `r_walk_ctx.py`, `cm_model.py`, `cm_layers.py`, `cm_feat.py`, `iv_syn.py`, все `am_*.py`, `S_AM_*`, `ALL_TRIALS.csv`, `CHECKPOINT.json` (ключей AMD нет), `rck.parquet`, `AM/*.parquet`. AM-DEC-0 остаётся; порог 0,15 и число повторов допуска (8) — не трогать, о допуске выводов не делать.
- `--check` только читает (sha256 выходов, `CHECKPOINT.json`, `ALL_TRIALS.csv` до и после). CLI-проверки — боевым путём (№ 182 в).

## Обязательные правила
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `mutations.md`, `dannye.md`. Тесты пишет тестировщик, не ты; `tests/` не трогать. `import torch` первым, потоков 1 (№ 152), если модули его тянут. Файлы ≤ 200 строк по возможности. Блоки владельца принимаются только в main (Ж-115).
Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc/`printf`/`cat >`/`> файл` с записью, без `sed -i`; файлы — только Write/Edit (хук проекта отказывает в записи оболочкой). Время — по `date` в момент записи.

## Запрещено
Правка существующих модулей и сохранённых рядов; чтение `.env`, `test_locked/`, опционных данных, RVI, implied volatility; запись вне владения своих листов.

## Отчёт
`templates/otchet_agenta.md`, ≤ 400 слов, «закрыто N из M», CHECK-команды; свои ошибки — первой строкой.
