# Задание: сторож тестов GT после законного допуска (Ж-297 п. 5; `mutations.md` № 204 г)

Роль: `kodir` в роли **тестировщика** (меняешь только тесты, код `models_v2/` не трогаешь). Время — по `date`. Обязателен `.claude/rules/polnota.md`. Блоки владельца, пришедшие тебе, — переслать координатору, не действовать (Ж-115).

## Цель
`tests/s18_wgt_helpers.py::real_artifacts` требует, чтобы боевых `docs/otchety/harj_struct/GT/FREEZE.json`, `ADMIT.json`, `ADMIT.lock` не было. После законного допуска GT 19.11 00:08 (фиксация `ff9794dc`, результат коммита `4576a5b2`) они существуют, и тесты `tests/test_s18_wgt_chk.py`, `tests/test_s18_wgt_run.py` дают ошибки (около 24 teardown errors). Нужно, чтобы сторож проверял то, ради чего он был: **тесты не создают, не меняют и не удаляют боевые артефакты GT**, а не их отсутствие.

## Требования
1. Снимок боевых `GT/FREEZE.json`, `GT/ADMIT.json`, `GT/ADMIT.lock` (sha256 или «нет файла») берётся до тестов и сравнивается после каждого теста, где сейчас вызывается `real_artifacts()`; любое отличие (создан, изменён, удалён) — падение с именем файла.
2. Сверх того сторож сверяет sha этих трёх файлов с закоммиченными в `4576a5b2` (`git show 4576a5b2:<путь>` через `subprocess`, только чтение) — тест не должен проходить, если боевой артефакт уже подменён до запуска.
3. `data/regen/harj_struct/W13/GT` по-прежнему не должен существовать (реальный ряд GT не считается).
4. Мутанты (в отдельной копии модуля-помощника или через monkeypatch в tmp, не в боевых файлах): (а) тест, изменивший боевой `ADMIT.json` (на копии пути) — пойман; (б) тест, создавший `W13/GT` — пойман; (в) старое правило «файлов нет» на текущем дереве — падает (так фиксируется причина). Боевые файлы GT при этом **не трогать** — подменяй пути `REAL_GT`/`REAL_OUT` на tmp-копию.
5. Законные артефакты допуска GT не удалять и не менять; результаты GT не менять.

## Проверка
- `OMP_NUM_THREADS=2 python3 -m pytest -q -p no:cacheprovider tests/test_s18_wgt_core.py tests/test_s18_wgt_pit.py tests/test_s18_wgt_syn.py tests/test_s18_wgt_chk.py tests/test_s18_wgt_run.py` — 0 errors, 0 failed (запиши итоговую строку).
- `shasum -a 256 docs/otchety/harj_struct/GT/{FREEZE.json,ADMIT.json,ADMIT.lock}` до и после прогона — совпадают с `37e4fa06…`, `89d37f2d…`, `2d1a142e…` (первые 8 знаков).
- Полную инфраструктурную регрессию **не запускать** (Ж-297 п. 5); IT-тесты не трогать.

## Владение
`tests/s18_wgt_helpers.py`, `tests/test_s18_wgt_chk.py`, `tests/test_s18_wgt_run.py` (только сторож и новые тесты мутантов), новый `tests/test_s18_wgt_guard.py` при необходимости; scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/gt/guard/`.

## Запрещено
Код `models_v2/`; боевые `--admit`, `--freeze`, `--tune`; любые записи в `docs/otchety/harj_struct/GT/` и `IT/`; seeds 93600–93999 и 94700–94999; CHECKPOINT, ALL_TRIALS, журнал, STATUS.md, `.claude/rules/*`; `.env`; `test_locked/` (включая find/ls). Команды: без `python3 -c`, `2>&1`, `2>/dev/null`, `/dev/null`, heredoc, `printf`/`cat >`/`echo >`/`sed -i`, `>`/`>>` в файлы проекта; файлы — только Write/Edit; без `git add/commit`. Один процесс pytest за раз.

## Отчёт
≤ 300 слов: сделано / проверено (вывод команд) / отступления.
