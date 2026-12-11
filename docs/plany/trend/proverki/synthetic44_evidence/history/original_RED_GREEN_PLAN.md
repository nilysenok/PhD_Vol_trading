# Red-old / green-fixed — только после отдельного root GO

Ниже план, ещё не исполнялся. Исправления NEW44 сделаны автором
по двум статическим замечаниям ДО первого runtime-red. Это явное
процессуальное отступление от test-first; будущий эксперимент не
переписывает историю как будто red был раньше исправления.

Исходные test assertions уже заданы независимо. Автор сохранил
before-fix snapshots точным inverse двух правок; manifest явно
называет reconstruction, а не утверждает исторический запуск.

1. После frozen source-ready скопировать11 файлов source44 в два
   ИЗОЛИРОВАННЫХ /tmp overlay. В first заменить только cel_cmd44.py
   архивным regression_beforefix/cel_cmd44.py. Во second заменить
   только cel_select44.py архивным старым. Фиксировать каждый SHA.
   ROOT/source43/tests не менять, остальной overlay идентичен fixed.
2. По отдельному GO один процесс за раз, одинаковые tests/окружение:
   red-old-control выполняет точный nodeid
   `test_trend_cel44_pipeline.py::test_verify_control_preserves_C02_WPA504_instead_of_zero_fallback`.
   Ожидается AssertionError для C02 wp_win504/level50 против0/0.
   Иная ошибка импорта/fixture НЕ доказывает red.
3. red-old-admission выполняет точный parametrized function nodeid
   `test_trend_cel44_grid_selection.py::test_nonfinite_metric_cannot_silently_be_admitted`.
   Выполнить ВСЕ15 параметризаций, без -k/-m/skip. Ожидаются отказы
   assertions для silently eligible NaN/+inf, не посторонняя ошибка.
   Часть -inf уже должна отклоняться старым кодом: не требовать, чтобы
   любая плохая цифра обязательно выявляла один и тот же старый дефект.
4. green-fixed: ТЕ ЖЕ точные nodeids с fixed overlay, затем полный
   новый набор44 включая fullcopy integration. Установленные ROOT43
   обязательны; кодROOT/CELsource43 не подменять leftoverTMP без
   явного дополнительного решения. Default canonical imports ROOT;
   TMP только явный TREND44_SOURCE с test-only overlay finder.
5. Логи/stdout/exit/SHA и конкретные assertion failures сохраняются.
   Матрица {oldsource,testnodeid,redreason,fixedsource,green} в RESULTS.
   Полный fixed прогон без deselected/skips/failures; root повторяет.

Пример будущей формы команды (не запускать до GO):

```
TREND44_SOURCE=/tmp/approved_overlay \
python3 -m pytest /tmp/trend44_tests -q
```

Кап2: не запускать синтетику одновременно с двумя другими расчётами.
Новые реальные модели44/рынок44/heldout запрещены во всех вариантах.
