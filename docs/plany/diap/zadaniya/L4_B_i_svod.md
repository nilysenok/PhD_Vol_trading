# L4. Генератор подхода B печати и сквозная таблица — kodir, 04.12.2026 13:50 (файл записан 14:20, после работы агента)

Своя ошибка дирижёра: этот файл не был записан до запуска агента (хук отклонил heredoc, запуск ушёл тем же сообщением). Агент работал по тексту запуска и отчётам L1–L3; владение соблюдено по факту (`git status`), см. `ZHURNAL.md` Д-004.

## Цель
1. Установить, каким кодом и из каких входов получен `moex_volatility/results/final/strategies/walkforward/wf_positions_B.parquet` (из него считаны напечатанные числа подхода B) для S5 и S6.
2. Если установлено — скрипт, строящий эти позиции из позиций A и файла прогнозов, со сверкой.
3. Сквозная таблица показателей из выхода `scripts/diap/pereschet.py` и флаг `--svod`: этап 2 — одна команда `python3 scripts/diap/pereschet.py --prognozy <файл> --vyhod <каталог> --svod`.
4. Тесты с подложенными ошибками.

## Владение
`scripts/diap/l4_*.py`, `scripts/diap/pereschet.py` (только флаг `--svod`), `tests/diap/test_l4_*.py`, `docs/plany/diap/L4_*.md`, `docs/plany/diap/GATES_L4.md`, `docs/plany/diap/tables/l4_*`, `docs/plany/diap/vyhod/l4/`.

## Правила и запреты
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `mutations.md`, `testy.md`, `pravki.md`. Не читать `test_locked/`, `docs/tables/strat_test/`, `.env`, данные после 03.02.2026. Формулу и параметры B под числа печати не подгонять.

## Результат
`docs/plany/diap/L4_OTCHET.md`, `GATES_L4.md` (закрыто 5 из 6; G1 «найти генератор» — ABANDON: в репозитории генератора нет).
