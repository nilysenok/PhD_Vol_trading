# Команды R18 до исторического допуска

Из корня своей PhD_Vol_trading_gl3v_gibrid на gl3-v-gibrid.
Синтетика, без истории:

```sh
/usr/bin/python3 -B -W error -m pytest -q -p no:cacheprovider docs/plany/gibrid/g006/reserve/r18/test_core18.py docs/plany/gibrid/g006/reserve/r18/test_clock18.py docs/plany/gibrid/g006/reserve/r18/test_scores18.py docs/plany/gibrid/g006/reserve/r18/test_engine18.py
```

Ниже только будущие команды, пока НЕ ЗАПУСКАЛИСЬ.
SOURCE_LOCK_SHA — SHA256 зафиксированного R18_SOURCE_LOCK.json.
EVALUATE_PERMISSION — SHA256 собственной заморозки
out/FORECAST_SEAL.json.gz, передаваемый только после следующего
явного разрешения ведущего. Его наличие не выводится автоматически
из успешного prepare и не заменяет отдельный сигнал.

```sh
/usr/bin/python3 -B docs/plany/gibrid/g006/reserve/r18/run.py --history-authorized SOURCE_LOCK_SHA --stage prepare
/usr/bin/python3 -B docs/plany/gibrid/g006/reserve/r18/run.py --history-authorized SOURCE_LOCK_SHA --stage evaluate --evaluate-authorized EVALUATE_PERMISSION
```

prepare не открывает новые потери. При отказе любой ветви новых
потерь0 у всего опыта. Engine.evaluate отдельно проверяет второй
токен, четыре SHA заморозки и полный общий барьер до целевых меток.
Автоматического stage=all нет. Для канонического загрузчика корень
и собственный каталог выставляются в sys.path самим run.py;
проверены прямой --help и импорт стандартного statistics.
Существующие out/файлы останавливают запись, а не заменяются.
