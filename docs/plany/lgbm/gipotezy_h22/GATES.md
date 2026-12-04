# GATES — лист В1-H22 (LightGBM h22: разбор и гипотезы)

Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Гейты записаны до работы (первая версия файла — все `pending`); EVIDENCE — вывод прогона 04.12.2026 11:13.

## G1 — таблица спецификации F3 / T400 с проверяемыми ссылками файл:строка
CHECK: `python3 docs/plany/lgbm/gipotezy_h22/diag/check_docs.py spec`
EXPECT: последняя строка `spec: OK, ссылок N, не найдено 0`, N ≥ 12
EVIDENCE: `spec: OK, ссылок 39, не найдено 0`

## G2 — не меньше шести карточек, у каждой все поля п. 4
CHECK: `python3 docs/plany/lgbm/gipotezy_h22/diag/check_docs.py cards`
EXPECT: `cards: OK, карточек K, полей не хватает 0`, K ≥ 6
EVIDENCE: `cards: OK, карточек 7, полей не хватает 0`

## G3 — каждая карточка называет ближайшую непрошедшую ступень и отличие
CHECK: `python3 docs/plany/lgbm/gipotezy_h22/diag/check_docs.py nearest`
EXPECT: `nearest: OK, карточек K, без ступени 0`
EVIDENCE: `nearest: OK, карточек 7, без ступени 0`

## G4 — диагностика воспроизводится одной командой, только t⁺ ≤ 31.12.2021 (иначе отказ)
CHECK: `python3 -W ignore docs/plany/lgbm/gipotezy_h22/diag/diag_h22.py --check`
EXPECT: последняя строка `check: OK`
EVIDENCE: `строк dev 21097, max t⁺ 2021-12-30, М17 dev F3 0.526468; входов 13` / `check: OK`. Дополнения той же формой: `diag_dop.py --check` → `check: OK`; `diag_ryady.py --check` → `рядов 34 из 34; корреляция bias и М17 dev по рядам +0.636` / `check: OK`.

## G5 — новых чисел на full нет
CHECK: `python3 docs/plany/lgbm/gipotezy_h22/diag/check_docs.py nofull`
EXPECT: `nofull: OK` (среди прочитанных файлов нет full / fwd / OTL; каждая строка документов со словом full и десятичным числом содержит путь к отчёту-источнику)
EVIDENCE: `nofull: OK`

## G6 — файлы листа лежат только в своём каталоге, не закоммичены и не добавлены
CHECK: `git status --short docs/plany/lgbm/gipotezy_h22 | wc -l`
EXPECT: число > 0 (каталог виден как неотслеживаемый; `git add` не делался)
EVIDENCE: `1` (строка `?? docs/plany/lgbm/gipotezy_h22/`); в индексе моих файлов нет (`git diff --cached --name-only` показывает только файлы дирижёра).

## Реестр
Закрыто 6 из 6.
