# L3. Слой позиций S5/S6 и команда пересчёта — kodir, 04.12.2026 12:45

Ориентир: ~90 мин · ≤ 4 процессов. Токены: порогов нет (Ж-244).
Блок владельца: Д-001 (`docs/plany/diap/ZHURNAL.md`), квитанция выдана.

Рабочая копия — только `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap` (ветка `gl3-v-diap`). В другие копии не писать. `.claude/` не трогать. Не коммитить.

## Цель
Одна команда `python3 scripts/diap/pereschet.py --prognozy <файл прогнозов> --vyhod <каталог>` строит позиции S5 Pivot Points и S6 VWAP для подходов A, B, C, D (дневной таймфрейм, 17 бумаг, комиссия 0,05 %, 2022 — 03.02.2026) тем же кодом и с теми же параметрами, что в диссертации. На исходном файле прогнозов диссертации результат совпадает с сохранёнными позициями. Подход A от прогнозов не зависит.

## Что уже известно (проверь, не верь)
- `docs/fastbt_spec.md` (прочитать целиком: §0, §1, §11, §16, §18): позиции S5/S6 A–D построил `moex_volatility/scripts/strategies_walkforward_v4_1.py` версии `c22a4b3` (`git show c22a4b3:moex_volatility/scripts/strategies_walkforward_v4_1.py`), вместе с `strategies_walkforward.py@c22a4b3`, `s5_rerun.py`, `s5s6_rerun.py`; текущая HEAD-версия `strategies_walkforward.py` другая и на втором тикере падает. В спецификации совпадение позиций 1,000 получено для MOEX и SBER.
- Сохранённые позиции: `moex_volatility/results/final/strategies/walkforward_v4/daily_positions_pre2026.parquet` (SHA-256 начинается `dd5ba5e22e36cf13`), `walkforward/wf_positions_{A,B,C,D}.parquet`. По спецификации печать B собрана из `wf_positions_B.parquet`, генератор которого неизвестен — установить, чем он отличается от B в `daily_positions_pre2026`, и найти генератор.
- Прогнозы диссертации: `…/strategies/data/vpred_aligned.parquet`, SHA-256 `8906a88bd9c1f9e38f0c40af0310fa7bcee54903679a91df62544b222def0e1d`; поля `date, ticker, sigma_h1, sigma_h5, sigma_h22`.
- В репозитории есть быстрый движок `fastbt/` с тестами эквивалентности старому коду (`fastbt/legacy.py`, `fastbt/approach_a.py`, `approach_b.py`, `approach_cd.py`, `fastbt/tests/test_s56_equiv.py`, `tests/test_rassl_s56_equiv.py`). Его можно использовать как исполнитель, только если на всех 17 бумагах он даёт позиции, совпадающие с исходным кодом; иначе исполнитель — исходный код версии `c22a4b3`, извлечённый в `scripts/diap/legacy_c22a4b3/` без правок логики (правки путей и точки входа — перечислить в отчёте).

## Сделать
1. `scripts/diap/pereschet.py`: вход — файл прогнозов того же формата; выход — позиции (тот же формат, что `daily_positions_pre2026.parquet`, только S5/S6, daily), выбранные параметры по (стратегия, подход, бумага, год), выбранный горизонт; манифест с SHA-256 входов и кода. Параметры стратегий, сетки, окна и период берутся из исходного кода и не меняются; аргументов, меняющих их, у команды нет. Проверка формата файла прогнозов на входе (поля, период, 17 бумаг, нет дат после 03.02.2026) — с отказом и понятным сообщением.
2. Режим `--sverka`: сравнение с сохранёнными позициями по (стратегия, подход, бумага, год) → `docs/plany/diap/tables/l3_sverka.csv` (число дней, доля совпавших, число ненулевых дней) и итог `OK` / перечень несовпадений. Несовпадение не подгонять: найти причину до строки кода или файла, записать.
3. Подход A: совпадение с сохранёнными позициями по всем 17 бумагам и годам 2022–2026; расхождение — по бумагам и годам, с причиной.
4. Подходы B, C, D на исходном `vpred_aligned.parquet`: то же. Записать, какой горизонт выбран по (бумага, год), и сверить с `walkforward_v4/tables/v4_horizon_selections.csv`.
5. Проверка, что прогнозы не заглядывают вперёд в самой команде: позиция дня t не меняется при подмене прогнозов дат > t (тест).
6. Тесты `tests/diap/test_l3_*.py`: синтетика с известным ответом для движков S5 и S6; подложенные ошибки, которые тест ловит: сдвиг прогноза на день вперёд, исполнение не по close сигнального бара, уровни pivot по текущей, а не прошлой неделе, подмена файла прогнозов при том же манифесте (`mutations.md` по теме, `dannye.md` Д1, Д2, Д5).
7. `docs/plany/diap/L3_OTCHET.md`: как запускать, время прогона, таблица сверки, что не совпало и почему, отступления.

Если полный прогон дольше ~60 минут — не сокращать сетку и число бумаг, а доложить время и запустить в фоне с журналом в `docs/plany/diap/tables/l3_progon.log`.

## Владение
`scripts/diap/pereschet.py`, `scripts/diap/l3_*.py`, `scripts/diap/legacy_c22a4b3/`, `tests/diap/test_l3_*.py`, `tests/diap/conftest.py`, `docs/plany/diap/tables/l3_*`, `docs/plany/diap/L3_OTCHET.md`, `docs/plany/diap/GATES_L3.md`. Выходные позиции — в `docs/plany/diap/vyhod/` (в git не добавлять файлы больше 5 МБ).

## Гейты (`templates/GATES.md`, до начала работы)
G1 `python3 scripts/diap/pereschet.py --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --vyhod docs/plany/diap/vyhod/ishodnye --sverka` → `OK` либо перечень несовпадений с причинами; G2 повторный запуск даёт побайтно те же позиции; G3 `python3 -m pytest tests/diap -q -k l3` → passed; G4 мутации падают (в отдельной копии); G5 `git status --short` — только владение.

## Обязательные правила
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `mutations.md`, `testy.md`, `dannye.md`, `pravki.md` (п. 9–11: логику исходного кода не «улучшать»). Блоки владельца — только дирижёру (Ж-115).

## Запрещено
Читать `test_locked/`, `docs/tables/strat_test/`, `.env`, данные после 03.02.2026 (отложенная выборка 02.03–10.11.2026 не открывается). Менять параметры, сетки, период. Менять файлы `fastbt/`, `moex_volatility/` и чужие тесты. Подавлять ошибки try/except. Выводить в терминал большие файлы целиком.

## Формат отчёта
`templates/otchet_agenta.md`, ≤ 500 слов; остальное — `L3_OTCHET.md`.
