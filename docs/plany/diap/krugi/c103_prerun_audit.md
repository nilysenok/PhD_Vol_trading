# C103: независимый pre-run вердикт

GO к отдельному разрешению parent на первый разработочный запуск.
Предзаписи75ed07c84/0e365c88b согласуются с прочитанным кодом.
Этот вердикт не является разрешением открытия проверки/OOS.
Историю C103 я не запускал; исторических результатов не оценивал.

Лично выполнено:
`python3 -m pytest tests/diap/test_c103_research.py -q`
Фактический результат:49passed in6.57s,exit0.
Расширение46→49 принято до моего прогона: terminal17:50→18:00
S5-2label, actual same-bar-fill mutation, naiveJan-cut mutation.

Проверены предметно:

- IRAO с20.01.2015: OHLC/DPS÷100,volume×100; прежний prefix
  неизменен, p×v и dividend/price инвариантны. Коэффициент100
  взят из первичных корпоративных фактов, не из отношения109,87.
  Raw источники/старые JSON/денежное ядро не меняются.
- Standard и raw view нормализуются до признаков/labels/E.
  A/Q0/P используют строго прошлые Mon–Fri standard даты.
  Реальные входы до2015 запрещены; causal2014labels допускаются.
- Четыре контроля фиксированы: original-unmasked-reference;
  original-cut-standard; normalized-cut-standard;
  normalized-cut-fullraw PRIMARY. Последний сравнивается с новыми
  правилами; диагностические версии не выбираются по результату.
- Cut обрабатывает весь поток2014 и блокирует унаследованную
  ненулевую серию до первого настоящего0: Janentry не создаётся.
  Lift — прошлое исполнение по timestamp<=raw; пропавший timestamp
  изменения вызывает ошибку, а не сдвиг исполнения.
- На общем fullraw frame сохраняются исходные цены/время исполнения,
  carry/выходы в weekend допустимы; новые события/входы Mon–Fri.
  Изменения дневного mark/экспозиции/ставки показаны как frame effect,
  не alpha. Gross weekend/out-of-window training — явное допущение.
- Последние252defined causal примера выбираются до finite-check;
  n<120/nonfinite/rank дают nofit без dropna/fallback. Future labels
  не попадают в прошлый fit; fixed lag до начала текущего часа строгий.
- Provenance содержит selected original/normalized inputs, actionfacts,
  точные control descriptors и замыкание static/literal-lazy imports.
  Whole raw SHA отсутствует. START fsync идёт до callback;
  SUCCESS/ERROR/INTERRUPTED и per-centre артефакты долговечны.
  --check не пишет; существующий independent-out отвергается до I/O.

После разрешения parent, без дополнительных параметров:
`python3 docs/plany/diap/krugi/c103_reproduce.py`

Затем независимый пересчёт в НОВЫЙ каталог:
`python3 docs/plany/diap/krugi/c103_independent.py --out data/run/diap_c103_independent_01 --author docs/plany/diap/krugi/c103_result.json`

Ограничения: источник units проверен по сохранённому отчёту,
а не повторной сетью; n8427/n8210 доступны как индексированный
первичный текст, прямой полный download ограничен. Финансовая
ликвидность/спред и достижение целей синтетикой не доказываются.

Старые18: irao_legacy_position_check.md фиксирует8сквозных carry.
Прежний numeric RAW PASS подтверждает воспроизводимость по смешанным
единицам, не экономическую правильность. Отсутствиеcarry у остальных
не исключает искажения ATR/Q0/сигналов. Старые числа здесь не менялись;
старые39/OOS не пересчитывались и не читались.

Гейты закрыты3из3. Открытых блокеров pre-run не выявлено.
