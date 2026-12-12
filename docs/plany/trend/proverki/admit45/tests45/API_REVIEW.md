# Tests45: source-only API review

Root разрешил чтение после независимого oracle и девяти test files.
Producer FILES.json SHA:
024ba070feaa603360aa0266d5f3f07119cc22215734670389fb0bff61eb7ae5.
Patch SHA:
2e62eddc981daede118c84cde1c71f6b76d2277abc2a3a6899cddc0b3bce5135.
Публичные контракты сверены с API.md/STATUS.md и методами grid/sel/select/
run/cmd; новая маршрутизация в пяти wiring-файлах просмотрена текстом.
Это не полный peer review production45 и не runtime проверка.

До чтения producer сохранён before_api/: все девять исходных Python-файлов
и их TEST_FILES.sha256 (SHAc89e8a9b19d499475bc4562ef42b39530853afc85e738bbeb058b0054d74fa67).
Собственные oracle/fixtures остаются неизменными:

- oracle45 f62fb018d5db32ed9cd2ac2e7187e9a3b3fa9d87fdc70420f8058cf474994e21
- fixtures45 65e6951addd8b75c51e9b5901992124d85f2d0bcb2d45fa475e6aa5de91d423b

Изменён ТОЛЬКО test_trend_cel45_storage.py: добавлены protocol helper
fake_financial_context и три сценария series_sink. Старые assertions,
test bodies, adapter и остальные восемь Python-файлов не менялись.
До: 1febc014ac82272586a8887ab5909c0a4a02cb10d1930b41c3ad0e92d2ae4b62.
После: 495f76a92b16d29b34195d2c674dd6c6c1a3ab578d282caa65ae6b2f88206c50.

Контракт producer: run_krug45(...,ledger=None,series_sink=None), callback
series_sink(pt,wc,wn) после rows/stats и до post-input guard/completed.
Тест использует реальный development ledger и guards, fake финансовый
producer. Два первых descriptor должны завершиться и получить callback
ровно один раз с теми же wc/wn objects. Третий вызывает sink RuntimeError,
UnitPricingError либо mutation эффективного input. Ни partial result,
ни completed третьей точки, ни execution неначатых точек не допускаются.
Unit fault дополнительно требует blocked_unit. Научный расчёт здесь не
подменяется и не утверждается: это исключительно протокол выполнения.

Имена/сигнатуры текущих tests соответствуют объявленным публичным API.
Изменений научных ожиданий ради source не сделано. Fullcopy сохранён без
skip и namespace fallback; genuine-dev precondition остаётся OPEN.
Python/AST/import/collection/pytest/model/data runtime0; ROOTwrites0.
