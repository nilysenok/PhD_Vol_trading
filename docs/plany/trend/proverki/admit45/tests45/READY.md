# Tests45: code-only packet

Preregisration commit: 8b6e6f3822bce690e509941e41fad6c7e6318af7.
Scientific body SHA:
f82fe3b58a970c59a3e64ba32bb45f6c8057f0ddd136789733cd730e82889e6f.

Девять Python-файлов: три независимых helpers, шесть test modules.
Их точные SHA — TEST_FILES.sha256; все файлы короче 500 строк.
Собственные oracle45/fixtures45 записаны до author API и чтения source45.
После первого пакета root разрешил source-only API review; прочитаны
API.md/STATUS.md и публичные методы freeze024ba070…. Собственные ожидания
не менялись, oracle/fixtures остались byte-exact. История — API_REVIEW.md.
Ни AST, ни Python/import/collection/pytest не запускались. ROOT не менялся.
Это готовность исходников к последующей адаптации API и source-only review,
не утверждение о собираемости или прохождении проверок.

Покрытие: 24 descriptors и графы; scalar tail/overlap; ORIGINAL phase latch;
строго прошлые own days; фиксированный N3/p50 shadow; N2/4 и отсутствие
замещения/перераспределения; две unit masks; запрет unpriceable actual cash;
removed UNKNOWN; orig17/floor/halves/calendar/У6; atomic append и ledger.
Явные semantic mutants: top2 вместо top3, потеря pair validity, неверный
overlap denominator. Другие неправильные трактовки ловят known answers.

Открытые пункты до исполнения:

- Source-only API сверка выполнена по freeze024ba070…; runtime compatibility
  остаётся непроверенной до отдельного GO.
- Same-pass series_sink(pt,wc,wn) покрыт protocol-only fake producer:
  identity/exactly-once/row-stat-before-sink/completed-after-sink,
  error/unit-error/input-mutation STOP и отсутствие partial return.
- Root GO на каждый вычислительный этап при общем лимите двух процессов.
- Native fullcopy node остаётся обязательным после настоящих dev45 rows.
  Он не содержит skip, смены namespace или подмены has_dev.
- Parent repeat, canonical CHECK и полный pytest после интеграции.

Ранний запуск возможен только по отдельному root GO. Пример команды
после такого разрешения (не исполнено; интерпретатор берётся у root):

```sh
PYTHONDONTWRITEBYTECODE=1 \
TREND45_TEST_ROOT=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend \
TREND45_SOURCE=/tmp/trend45_impl/scripts/trend \
python3 -m pytest -q /tmp/trend45_tests \
  -k 'not test_fullcopy_open_svod_itog_and_check_without_ROOTwrites'
```

Один deferred node заявлен до первого исполнения; никакой другой тест
не исключается. При genuine integration запускать весь пакет без -k.
Synthetic OHLC/cashbook/rates создаются fixtures; fullcopy отдельно
использует существующий actual_performance_rate, это не новые price bars
и не выдается за полностью синтетический исторический источник RF.
