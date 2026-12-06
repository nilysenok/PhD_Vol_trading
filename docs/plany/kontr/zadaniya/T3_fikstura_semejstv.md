# Задание T3 — фикстура `SEMEJSTVA_OTCHETA.csv` в прежних тестах отчёта — 06.12.2026 22:00

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить. Роль — тестировщик (не автор реализации): код `moex_volatility/` не править.

## Причина
Лист K26 (блок К-029: «Доля совпавших знаков, отдельно по каждому семейству») добавил в отчёт обязательный вход `SEMEJSTVA_OTCHETA.csv` (`variant,semejstvo_otcheta`); нет файла — `FileNotFoundError` (`otchet_semejstva.py`, описание — `docs/plany/kontr/pravila/OTCHET_FORMAT_K26.md`). 13 прежних тестов (`tests/test_kontr_pr_k19_otchet.py` — 7, `_k20_otchet.py` — 3, `_k21_otchet.py` — 3) строят отчёт во временном каталоге без этого файла и падают. Решение дирижёра (класс B): в их временные каталоги добавляется синтетический файл семейств; проверки не ослабляются.

## Владение
`tests/test_kontr_pr_k19_otchet.py`, `tests/test_kontr_pr_k20_otchet.py`, `tests/test_kontr_pr_k21_otchet.py` (и общий помощник этих тестов, если каталог строит он) — **только добавление записи файла `SEMEJSTVA_OTCHETA.csv` в построение временного каталога** (все открытые варианты фикстуры, одно-два семейства). Ни одного `assert` не удалять и не менять; новых пропусков (`skip`, `xfail`) не вводить. `docs/plany/kontr/GATES_T3.md`.

## Гейты
G1 `python3 -m pytest tests/test_kontr_pr_k19_otchet.py tests/test_kontr_pr_k20_otchet.py tests/test_kontr_pr_k21_otchet.py tests/test_kontr_pr_k26_otchet.py -q -p no:cacheprovider` — зелёные; G2 `git diff -- tests/test_kontr_pr_k19_otchet.py tests/test_kontr_pr_k20_otchet.py tests/test_kontr_pr_k21_otchet.py` — только добавленные строки записи файла, ни одной удалённой или изменённой строки с `assert`; G3 `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider` — зелёный целиком (число passed — в отчёт).

## Запрещено
Править код, прочие тесты, таблицы; heredoc / `cat >` / `sed -i` / `tee` / `python -c` с записью (только Write/Edit); читать `moex_volatility/kontr/out/pravila/vorota/`; `.env`; сеть. Красные `tests/test_gl3v_*` — чужой блок, не трогать.

## Отчёт
≤ 150 слов: что добавлено, вывод трёх команд, «закрыто N из 3».
