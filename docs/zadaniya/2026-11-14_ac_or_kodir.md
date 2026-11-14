# Задание кодеру — лист AC-OR (Ж-271, этап AC): оракул полной архитектуры и предпроверка доступного преимущества, 14.11.2026 16:51 по date

Блок владельца: `docs/zadaniya/2026-11-14_harj_k2s_blok.md` (Ж-271) — п. 4. Блоки владельца принимает только дирижёр (Ж-115). Весь проект **не перечитывать**.

## Контракт
`docs/otchety/harj_struct/S_AC_SPEC.md` — разд. 3–4 (генератор, уровни), **5.3** (сценарии и правило замены), **5.4** (θ_T^or), **5.5** (сиды), **5.6** (лист AC-OR: О.1–О.3, ключ `S.AC.OR`, `S_AC_OR.csv`, кэш `data/regen/harj_struct/AC/tune/<scen>_r<r>.npz`), разд. 9 (API `ac_or`, мутации листа). Гейты — `GATES_AC.md` O.G1, O.G2. Генератор — `models_v2/s18/ac_world.py` (лист AC-CORE, проверен дирижёром 16:50: `--check-fixed --check-pit --check-nest --check-path` rc 0) — импортом, без правок. Проба архитектора: `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ac/gfull_probe.py`, `DECL.md` (правило θ_T^or объявлено там до проб — следовать ему).

## Обязательно
- Только настроечный набор `[20261114, 271, 1, r]`, r = 0…15. Проверочный — не вызывать.
- Правило θ_T^or, предпроверка, правило замены сценария — **ровно** как в 5.3–5.6; ничего не подбирать после просмотра. Если предпроверка не пройдена — применить правило замены 5.3 механически, иначе AC-DEC-0п; записать.
- Мера e — `ac_world.e_of` (отступление AC-CORE: формула r − ln r − 1 вместо `r_loss.ell`, расхождение 1e-17 — сохранить единообразие и упомянуть в шапке CSV).
- `write()`: **все проверки до любой записи** (класс № 174/186), CHECKPOINT — слиянием ключа `S.AC.OR` в `docs/otchety/harj_x1/CHECKPOINT.json` в формате писателей `json.dumps(c, ensure_ascii=False, indent=1, sort_keys=True)` без перевода строки в конце; прочие ключи побитно те же (проверить до записи). Реестр `ALL_TRIALS.csv` не трогать.
- `--check`, `--check-pre` — только читают (хэш выходов до/после).
- ≤ 2 процессов счёта (`spawn`, потоки 1, `import torch` первым — № 152; синтетика под `amd_guard`).

## Владение
`models_v2/s18/ac_or.py` (можно `ac_or_chk.py`), `docs/otchety/harj_struct/S_AC_OR.csv`, ключ `S.AC.OR` в `docs/otchety/harj_x1/CHECKPOINT.json` (только он), каталог `data/regen/harj_struct/AC/tune/`; scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ac_or/`. Тесты не писать. Не трогать `ac_world*`, `al_*`, `am_*`, `amd_*`, `r_*`, `cm_*`, `s15`, `s16`, `S_AL_*`, `AC_DX*`, реестр.

## Правила
`.claude/rules/polnota.md` целиком; `dannye.md`. Запрещено: `.env`, `test_locked/`, опционы, RVI, IV, реальная RV t⁺ окна D_M. Время — по `date`. Запуск — `PYTHONPATH=. python3 …`. Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc/`printf`/`cat >`/`<<<` с записью, без `sed -i`; файлы — инструментами Write/Edit. Долгий счёт — в фоне с выводом в файл scratchpad.

## Ответ дирижёру (≤ 500 слов)
Первой строкой — verdict предпроверки и ḡ_full [нижняя 90 %] для S-mem′, S-int′, S-rob′ на 16 повторах; θ_T^or; была ли замена сценария; затем сделано / не сделано / проверено (команды) / отступления / требует решения; «закрыто N из M».
