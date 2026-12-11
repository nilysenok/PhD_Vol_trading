# C106 — независимая синтетика до R

PASS:108 тестов,36,83с, exit0. История/реальные
модели C106 не запускались; цели не объявлены достигнутыми.

Собственные реализации проверяют четыре immutable
source-политики, fresh2015/shadow2014 исполнения,
global closed-campaign score и две смеси. Все шесть
положительных примеров совпали с автором. Отдельно
проверены first-event, prefix, extrema ties/gaps/v0,
historical VWAP, frozen зоны/γ, UNION и campaign masks,
переходы div/cap/нулевогоα без восстановления old ID.

Known fractional book совпал с I и собственным
денежным редуктором: tax0.87 один раз, actual fees
по net delta, одна ненулевая серия для W5, actual
net отличается от weighted shadow book на0.0002.
Мой первый ручной oracle счёл raw div уже net;
тест выявил ошибку ожидания, исправлен только oracle.

Найдены и закрыты до R: future rewards до purge,
подмена формулы supplied score, int(nonunit u),
NaN γ-пары как dropna, phantom admission intent.
Семь реальных RED production проверок раскрыли
presence-only проверку shadow/masks/alpha; ещё одна
RED — несвязанный G при согласованных softmax/masks.
Теперь required tables/fullgrid/closed labels/actual
unit fees/selected IDs/counts/G проверяются failclosed.
Все14 monetary views требуют полных scalar outputs,
включая0-trade случаи. Политики и тесты не ослаблены.

Собственный historical CLI готов и испытан реальным
entrypoint на known-input toy:8 callbacks,14views,
все6 новых политик с положительной позицией; ошибки
после3SUCCESS сохраняют START/ERROR и partial SHA.
В toy подставлены loader/known indicators/legacy
controls, не сами новые policies/positions. Реальный
CLI вызывает только bounded≤30.12.2021 loader после GO.

Shared: immutable unit/rate loader, reporting P,
публичные legacy E controls. Новые six signals,
dual executions, scoring и mixture независимы от
author labels/positions. Own book/W5 — прежние
независимые редукторы c104/c103. Exact array SHA
сохраняются отдельно; cross-implementation floats
rtol0/atol1e-10; IDs/masks/intents/fills/shape и
branch decisions сравниваются EXACT без epsilon.

Card SHA:
4ae91c117d9ba62f144234a3ce173b0be768b8a6e9100cca80f946a290c472f0.
Proof `c106_synthetic_proof.json`,106 code/test
bindings+8contracts, SHA:
49d48148a13bfc20f76869b1dc167412e0d6302f8c5bb80fb73f12b26dfb0aaa.

CHECK: `python3 -m pytest tests/diap/test_c106_research.py -q`

Только после отдельного root GO независимый RUN:
`python3 docs/plany/diap/krugi/c106_independent.py --out data/run/diap_c106_independent_01 --author-run data/run/diap_c106_author_01 --parent-go C106_ROOT_GO --synthetic-proof docs/plany/diap/krugi/c106_synthetic_proof.json`

Сопоставление после сохранения own inventory —
saved-only, отдельного пересчёта стратегий не делает.
Исторический matching/метрики пока PENDING.
C105 frozen bytes не менялись, его saved review
остаётся первым приоритетом по завершении root RUN.
