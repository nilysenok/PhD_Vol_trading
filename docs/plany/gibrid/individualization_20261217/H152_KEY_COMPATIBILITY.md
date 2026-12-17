# H1522018: совместимость ключей и личного point-target

Root разрешил только уже выгруженные H152 METADATA/3 keys и подписанные S01 date/ticker keys. Выполнен `python3 -W error -m docs.plany.gibrid.individualization_20261217.h152_key_compatibility`. Итог **PASS 51/51, различий 0**. Forecast/RV/θ/loss payload не читался; Parquet не открывался.

В каждой личной S01 оси найдена исходная origin date s_j и проверено точное равенство H152.tp=s_{j+h}, при обеих датах в 2018. Кроме совпадения найденных строк проверена двусторонняя полнота: missing, extra и wrong-target sets. Ничего не удалялось/подменялось ради совпадения. Invalid RV sign/quality не участвует в key axis и не декодировался.

| h | Строк на каждое из 17 имён | Всего H152 keys | Missing | Extra | Target different |
|---|---:|---:|---:|---:|---:|
| 1 | 253 | 4301 | 0 | 0 | 0 |
| 5 | 249 | 4233 | 0 | 0 | 0 |
| 22 | 232 | 3944 | 0 | 0 | 0 |

Точные per-name строки: `h152_key_compatibility/counts.csv` (51 строка). `differences.csv` содержит только header: различий нет. `RESULT.json` связывает hashes H152 METADATA receipt, signed S01 verdict и исходного keys CSV. Это доказывает target/key equivalence на данном DEV домене, **не равенство information set/времени выдачи**. Common late-decision-time предложение требует своего протокольного вывода; не переименовываем H152 в 09:00 и не меняем labels.

Первый запуск checker остановился на CSV header `date,ticker` (S01_KEY_DOMAIN), до создания output. Сохранён `H152_KEY_CHECK_STOP0.txt`; reader исправлен на точный header-aware DictReader, затем один успешный rerun. Это ошибка нового key checker, не source defect и не primary H152 metadata failure. Численные поля не затрагивались.

Историческая independent accepted H152 byte signature **не подтверждена**. Проведён только filename discovery и `rg -l -F` трёх точных SHA по manifest/SHA/metadata именам в известных roots `krug_152`, `g006/calendar`, `source_closed_forward`; совпадений не найдено. Закрытые certificates, θ/метрики, произвольные JSON roots не открывались. Результат ограниченного поиска не доказывает отсутствия старой подписи где-либо. Статус остаётся **CURRENT_BYTES_ONLY**, не falsely accepted-byte proof и не запрет продолжать metadata/clock аудит.

Прочитанные текущие H152 source SHA уже зафиксированы root metadata run и не менялись. Здесь нет нового прогноза, refit/backfill, model selection, новых trials или quality admissions. Следующий шаг — root-owned review/common clock specification и отдельно ограниченный numerical comparator grant при его необходимости.
