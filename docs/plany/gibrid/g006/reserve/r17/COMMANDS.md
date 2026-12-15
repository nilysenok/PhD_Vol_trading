# Команды R17

Все команды из корня PhD_Vol_trading_gl3v_gibrid, gl3-v-gibrid.
Синтетика не читает историю:

```sh
/usr/bin/python3 -B -W error -m pytest -q -p no:cacheprovider docs/plany/gibrid/g006/reserve/r17/test_model.py docs/plany/gibrid/g006/reserve/r17/test_axis.py docs/plany/gibrid/g006/reserve/r17/test_scores.py docs/plany/gibrid/g006/reserve/r17/test_engine.py
```

Историческая команда ниже пока НЕ ЗАПУСКАЛАСЬ. После отдельного
сигнала ведущего токеном служит SHA256 зафиксированного
R17_SOURCE_LOCK.json; он передаётся явно, без автодопуска.

```sh
/usr/bin/python3 -B docs/plany/gibrid/g006/reserve/r17/run.py --history-authorized SOURCE_LOCK_SHA --stage prepare
/usr/bin/python3 -B docs/plany/gibrid/g006/reserve/r17/run.py --history-authorized SOURCE_LOCK_SHA --stage evaluate
```

prepare не открывает новые агрегированные потери. evaluate требует
предварительный допуск истории и неизменный FORECAST_SEAL.json.gz.
При недостаточной поддержке никакие 108 потерь не вычисляются.
Любой существующий out или файл результата останавливает перезапись.
Повтор производится только по отдельно зарегистрированному решению.
