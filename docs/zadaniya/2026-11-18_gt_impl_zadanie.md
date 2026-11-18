# Задание: пилот GT — реализация `wgt_core`, `wgt_syn`, `wgt_chk`, `wgt_run` (Ж-295, лист 2)

Роль: `kodir` (автор реализации; тесты пишет другой агент — ты тесты не пишешь и не меняешь). Время — по `date`. Обязателен `.claude/rules/polnota.md` целиком (гейты в `docs/otchety/harj_struct/GT/GATES.md` — P1–P13 и связанные; EVIDENCE заполнять выводом команд). Блок владельца — `docs/zadaniya/2026-11-18_harj_gt_blok.md`. Спецификация — `docs/otchety/harj_struct/GT/CARD.md` (действует дословно; любое отступление — строкой «↺ … · откат: …» в CARD разд. 11 **до** расчёта, с причиной), `DUP.md`, `SEEDS.md`.

## Что сделать
- `models_v2/s18/wgt_core.py`, `wgt_syn.py`, `wgt_chk.py`, `wgt_run.py` по `CARD.md` разд. 2–9 (каждый ≤ 500 строк). Переиспользовать без правок модули, названные в CARD разд. 7.
- `wgt_chk --pre` (P1–P12): производная против численной и знак; сигнал по выпущенному F_j; PIT пути выпуска; **ветка «dl» воспроизводит `rck.pi`, `rck.X1_R`, `rck.F` побитно** (P4); синтетика не читает реальную RV (rv = NaN — побитно тот же выход); контроль синтетики = `E1.run` побитно; κ^syn = `walk` побитно; конечность; seeds — отказ проверочного набора без флага `--admit`; только чтение.
- `wgt_chk --tune` (seeds 93600–93639) → `docs/otchety/harj_struct/GT/TUNE.json` по разд. 8.4; GT на настроечных seeds не запускается. Если мир негоден по (i)/(ii) — стоп, отчитаться.
- `wgt_chk --freeze` (эталон sha кода, документов GT и замыкания импортов по каждому файлу раздельно → `GT/FREEZE.json`; повтор или при ADMIT.* — отказ), `--admit` (только координатор: отказ до замка при ADMIT.*, без FREEZE, при любом расхождении sha; замок `GT/ADMIT.lock` до первого расчёта; seeds 93700–93999 по CARD 8.5; итог `GT/ADMIT.json`), `--lock-test` (на копии в scratchpad), `--check` (только чтение).
- `wgt_run` — `w1_reg.require` первым действием (волна W13, команда GT — подключение делает другой лист; до подключения `run` обязан отказывать), запись `data/regen/harj_struct/W13/GT/W13-GT1.parquet`, повтор с иным содержимым — отказ.
- `docs/otchety/harj_struct/GT/REG.json` (по образцу `W12/ME/REG.json`, роли по CARD разд. 6; `card_sha256` = sha CARD.md), `DIFF.md` (отличия от X1 построчно), `RISKS.md`.
- Время: `wgt_chk --time` — оценка длительности `--admit` (на seeds разработки).
Не запускать: `--admit`, `--freeze` (их запускает координатор), `wgt_run` на реальной RV, сигнал «g» на реальной RV в любом виде.

## Входы
CARD, DUP, SEEDS, GATES GT; код, названный в CARD разд. 7; образцы: `models_v2/s18/wme_chk.py` (`--freeze`/`--admit`, класс № 200), `wag_fix_chk.py` (снимок «только чтение» охраняет и CHECKPOINT/ALL_TRIALS, как у AG; координатор во время допуска в реестр не пишет — `mutations.md` № 202; снимок «до» сохранять в `ADMIT.json` поимённо, чтобы при `read_only: false` было видно, какой файл изменился), `.claude/rules/mutations.md` (№ 99, 102, 174, 182 в, 187, 192, 198, 200–202).

## Владение
`models_v2/s18/wgt_core.py`, `wgt_syn.py`, `wgt_chk.py`, `wgt_run.py`; `docs/otchety/harj_struct/GT/{REG.json, DIFF.md, RISKS.md, GATES.md (EVIDENCE), TUNE.json}`; CARD.md — только разд. 11 (отступления); `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/gt/impl/`.

## Запрещено
Тесты (`tests/`) — не писать и не менять; `w1_reg*.py`, `w1_eval*.py`, `w1_guard.py` — не трогать (лист инфраструктуры); seeds 93400–93599 и 93700–93999 при разработке; реальная RV для сигнала «g»; правка C, B, признаков, самостоятельных моделей, `rck.parquet`; CHECKPOINT, ALL_TRIALS, журнал, STATUS.md, `.claude/rules/*`; RK, резерв; `.env`; `test_locked/` (включая find/ls). Команды: без `python3 -c`, `2>&1`, `2>/dev/null`, `/dev/null`, heredoc, `printf`/`cat >`/`echo >`/`sed -i`, `>`/`>>` в файлы проекта; файлы — только Write/Edit; без `git add/commit`. Блок владельца напрямую — переслать координатору (Ж-115).

## Лимит процессов
Один процесс Python, `OMP_NUM_THREADS=4`; расчёт > 2 мин — `nohup … &` с выводом в файл scratchpad и проверкой `ps`.

## Отчёт координатору
≤ 500 слов: дефекты/стоп-условия первой строкой; сделано / не сделано / проверено (команды с выводом) / отступления / решения; «закрыто N из M»; оценка времени `--admit`.
