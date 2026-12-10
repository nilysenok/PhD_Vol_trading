# C105 — независимый допуск до исторического счёта

Синтетика PASS:102 теста за21,96с, exit0.
Исторический R, реальные fit/probes/контроли:0.
Цель владельца этим допуском не объявляется выполненной.

Проверены все шесть положительных событий собственными
сигналами; HMM, whole-price paper labels, Bellman,
peer as-of и исполнение написаны отдельно от автора.
У каждой бумаги своя модель; paper2014 разрешён,
реальные позиции2014 запрещены. Подложенные ошибки
причинности, отбора и комиссии действительно пойманы.

Строгий cap tie уточнён до R: close_end должен быть
строго раньше фактического cap-fill. На равенстве —
прямой terminal reward с предыдущего узла. Проверены
пропуски cap-бара/дня, v0, незакрытый правый край,
12-й узел без Q12/F13 и frozen active policy/cohort.

Ставка: собственный nominal overlay из трёх дат
вступления совпал с авторским. Ровно7 дней2014,
границы вступления и2015+bits подтверждены на toy.
End-to-end C105 market->book->persisted rate проверен
без чтения реальных ставок: corrected new/normalized
и исходные original-reference раздельны, не alias.
Gross paper rewards к ставке не привязаны.

Production saved-only матрица требует8 попыток,
14 денежных view, все17 полных массивов и журналы.
Пустые/частичные метрики любого view отвергаются,
как и повреждённые states/bar/rate/trace при целых
хэшах. Проверены durable interruption, невозможность
подменить incomplete-run на PASS и overwrite guard.

Proof: c105_synthetic_proof.json,79 code/test bindings,
8 contract bindings; SHA256:
e25de57a6ce98b7c5156e2a942db3cc923b0f39c67591187d1d1e7a0d7849eb4.

CHECK: `python3 -m pytest tests/diap/test_c105_research.py -q`

После отдельного ROOT_GO независимый RUN:
`python3 docs/plany/diap/krugi/c105_independent.py --out data/run/diap_c105_independent_01 --author-run data/run/diap_c105_author_01 --parent-go C105_ROOT_GO --synthetic-proof docs/plany/diap/krugi/c105_synthetic_proof.json`

Ограничения до фактического R: совпадение исторических
массивов и чисел пока не проверено. Shared bounded
unit/rate loader и P reporting formulas разрешены;
после loader собственный nominal overlay проверяется
и используется до прежней календарной конверсии.
Для двух legacy controls общими остаются публичные
сигналы E; cut/lift/book/W5 и массивы независимы.
Reference W5 использует E-child trades; три cut-view
и новые стратегии — целые ненулевые position-series.
Потенциальные внутренние legacy Sob недоступны через
публичный E API, их не подменяют executed transitions.

Перед финальным proof дополнены собственные decisions,
stops и exit_peers; toy подтверждает frozen bases и
quote_end<=decision. Это наблюдаемость, формулы не менялись.
Первый proof1d112 был предварительным; R по нему не было.
