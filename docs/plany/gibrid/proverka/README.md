# Независимый пересчёт гибрида

Запуск из корня копии `PhD_Vol_trading_gl3v_gibrid`.
Проверки только читают сохранённые ряды и таблицы.
Используются Python, NumPy, pandas, pyarrow и SciPy.

```sh
PYTHONPATH="$PWD" python3 -W ignore docs/plany/gibrid/proverka/krug25_sostav.py
python3 docs/plany/gibrid/proverka/krug25_metriki.py
python3 docs/plany/gibrid/proverka/krug26.py
python3 docs/plany/gibrid/proverka/krug27.py
python3 docs/plany/gibrid/proverka/krug28.py
python3 docs/plany/gibrid/proverka/krug29.py
python3 docs/plany/gibrid/proverka/paket_g21.py
python3 docs/plany/gibrid/proverka/paket_g28.py
```

Первая проверка воспроизводит расчёт h22 прежними
слоями на самостоятельно сформированном разрешённом
наборе столбцов, физически удаляя остальные. Проверки
метрик используют отдельные реализации QLIKE, DM–NW
и Холма. Круги 27 и 29 пересчитывают ранний выбор
перед чтением оценочных рядов. Круг 28 пересчитывает
три прогноза по слагаемому и проверяет даты известности
по реестру рекомендаций круга 19. Круг 26 также может
сверить оригиналы с параметром `--originals-dir`,
описание и хеши — в `../krug_26/SOURCES.json`.
