# C104 — независимый pre-run synthetic PASS

106тестов PASS8.99s на текущих байтах; все новые C104файлы
<=500строк, функции<=60. Реальная история/контроли104 ещё0.
Научного результата/достижения цели здесь пока не заявляется.
Отдельное parent GO перед историей обязательно.

Прочитана карточка397cb0180 после367строчных уточнений.
S5-3 принимает каждый raw confirmed-low j>=entry, оба crossing
бара STANDARD; ранний cross гасит квоту, same-day fill18:00+
разрешён, cap6будней только от actual entry. Пары/тройки
S6 фиксируются после current compressed-update, без reanchor.

Синтетика покрывает все6положительных событий и собственные
6reducers/executor, extrema right-close/равенства/дырки/v0,
PNF большой гэп без выдуманных колонок, historical VWAP во
впадинах/фиксированные якоря, tick-rule tie/overshoot, sixth
observed-bar expiry/no-rearm, standard-current/previous cross,
early quota, next-open/entrygap/highlow, v0 pending/cap,
missingcapday, dividend ban, warmup positions/pending0,
forward units и неизменность старого prefix от future action.
Current ATR/Q0 только прошлые даты, нулевые дневные суммы
Q0 не удаляются; будущие цены/объёмы не меняют старое.
Действительные мутации future availability/currentATR/future
volume/reanchor/signal-fill/fee ловятся известными oracle.

Финансовый actual I-adapter сверён с ручным log+div−fee
ответом и whole-series/W5journals; собственный money helper
сверён отдельно, включая public E-child reference basis.
Production saved verifier: положительный fixed8attempts/
14views zero-trade случай и28empty/partial negative cases
для КАЖДОГО центра/controlview. Даже0trades не выключает
полную финансовую схему; external loader/P.celi запрещены
во время saved-check, actual target bytes/values сохраняются.
Generic ArtifactStore integrity-only тесты отделены от
production wrapper; incomplete != complete PASS.

Найденные до истории дефекты автора закрыты тестами:
- Удаление START+SUCCESS целогоattempt давало ложный PASS.
  Теперь sealed lifecycle prefix/completion/file inventory,
  уникальные начала/исходы и fixed production8/14.
- Отсутствовали persisted rate/W5journals; они добавлены.
- В ranking сверялись IDs, но не значения исходных trade
  полей; теперь ranking/selected связаны с trades полностью.
- Partial metrics обходили денежную проверку; теперь
  непустой partial — отказ, empty допустим только generic;
  production всегда требует14полных финансовых views.
Тесты не ослаблялись, engine/старые тесты не менялись.

Собственный C104replay готов: независимые prior-day context,
extrema/compression/PNF/anchors/flow/divergence и next-open
state machine. Shared: bounded normalized loader/unit-view,
P итоговые формулы, public E legacy positions/child trades.
Cut/lift/book/series/rank собственные, E/global hooks нет.
Сохраняются все6+4controlview полные позиции/переходы,
bar money/daily/rate/whole-series/ranking/reduced-days;
у новых6 — events/decisions/states. Internal legacy Sob
unavailable_public_E_API, transitions не подменяют сигналы.
Reference child-trade basis маркируется отдельно.

JSON proof: `krugi/c104_synthetic_proof.json`,57boundfiles,
включает код/тесты/card/IRAO facts/точные goalCSV bytes+values.
SHA70a258a56d3bd89b2a11c44c08941b436c1d3d3188526688ba8a40b5d66d5f2c.
Metadata/current-byte guard личноPASS без вызова истории.
Любая правка связанного файла требует нового proof.

CHECK:
`python3 -m pytest tests/diap/test_c104_research.py -q`
После отдельного parent GO, только новые outputs:
`python3 docs/plany/diap/krugi/c104_reproduce.py run --out data/run/diap_c104_author_01 --parent-go C104_ROOT_GO --synthetic-proof docs/plany/diap/krugi/c104_synthetic_proof.json`
`python3 docs/plany/diap/krugi/c104_independent.py --out data/run/diap_c104_independent_01 --author-run data/run/diap_c104_author_01 --parent-go C104_ROOT_GO --synthetic-proof docs/plany/diap/krugi/c104_synthetic_proof.json`
Команды здесь не запускались. Parent может повторить CHECK,
зафиксировать те же байты и дать отдельный запуск fixed6+controls.
