# Precount43 — независимый статический review до realdata

Проверены текст precount43.py, PLAN43_PRECOUNT.md, GATES.md и draft
MANIFEST.json. Harness/модули43 не импортировались, AST/pytest/численные
проверки/чтение реальных данных этим review не запускались.

## Контракт

Data-only scope согласован: три прежних bounded parquet (rawH1,
IMOEX, effective-key-rate), старый stream-cut dividend CSV и явно
разрешённый parent non-price VTBR2024 metadata anchor. Нет run/grid,
позиционных симуляций, Wide/P&L/Sharpe/новых trials, новых gate или
reference_arrays/excess_flags. Старый D3 build_market используется
только для OHLC/cash-представления. Записи audit-hook ограничены TMP.

17 actual H1 names, duplicate/finite/positive/OHLC guards, old D-close
с lastH1 на наблюдённых днях. Presence строится из H1, а не ffilled D;
unknown соседние интервалы остаются unknown, знаменатель не16.
Сравнение dailyTR с H1 reinvestment не навязывается.

Cash source читается дважды по прежнему cutoff record_date до разбора
будущих сумм. Старый unit_mult применяется один раз, нормализованный
svod сверяется с сырым CSV; REF.validate_cash_book сверяет net cash,
gap dates и coincident суммы на D/H1/H4 с gross×.87 один раз.
Missing source/пустой svod/bad accepted cash дают ошибку, а неD0.
Отсутствие принятого события остаётся прежним допущением D0, не новым
coverage сертификатом. Контракт единиц проверяется отдельно от полноты.

Ставка — старый RATE_MACRO/value/100; явный календарный ffill/asof
сравнивается с D.read_rate, включая выходные и prior coverage.
kr_diss не вызывается и не подменяет индикаторную ставку.

## Замечания и исправления автора

1. Исходный guard сравнивал дату как date[:10], поэтому принимал
   `<2021-12-31 12:00` до I/O, хотя это включает запрещённое31.12.
   Автор заменил на timestamp-aware datetime.fromisoformat, проверку
   структуры DNF/predicates/types и timezone refusal. Теперь разрешено
   только <начало31.12 или <=конец30.12 в каждой OR-ветви.
   Дополнительно автор отвергает fractional seconds точнее6 знаков,
   чтобы datetime.fromisoformat не усекал nanosecond upper bound до
   разрешённого midnight. Это статическое доказательство по коду,
   runtime ещё не заявлен.
2. Исходный PASS_OLD_CONTRACT_ONLY не отделял внутреннюю cash-сверку
   от непринятого provenance train corporate actions. Автор исправил:
   mechanical_checks_passed=true остаётся со статусом
   BLOCKED_PENDING_PARENT_UNIT_PROVENANCE_REVIEW и trading=false,
   models=0,trials=0. Неразрешённые единицы не становятся PASS.
3. До freeze запросил закрепить небольшие svod/corporate_actions и
   прежний unit evidence в before/after provenance. Draft frozen
   содержал только code/card/registry/gate; два чтения svod между собой
   не заменяют pin исходного денежного договора. Для больших parquet
   full-file SHA запрещён планом; bounded content/schema SHA и source
   stat before/after дают ограниченное свидетельство без чтения future.

Пункт3 закрыт в финальном frozen draft: source stat(size,mtime_ns,
ctime_ns,inode,device) до любых загрузок и после всех сверок для обоих
CSV и трёх parquet, для parquet также вокруг каждого чтения. Любой
дрейф блокирует. В результат идут только bounded frame/book/corporate
hashes; весь future-containing CSV/parquet не хэшируется. Прежний
div_vtbr_popravka.md включён в frozen SHA. План прямо ограничивает
доказательство: stat pin не криптографический checksum всего источника.

Финальный статический вердикт: контракт пригоден для отдельного
разрешения parent на ОДИН data-only запуск, новых открытых замечаний
по заданному scope нет. Review не является GO и не выдаёт реального
результата precount. После разрешённого чтения решение о прежних единицах
и переходе к smoke остаётся у parent; автоматического перехода нет.

Проверены финальные identity:
manifest e4032fa1ae7f828f22974085ba3b3116d6fee01c85ed47e29f272ef80424afa2;
harness 95d756dba45249aacaa7ac8c3ba98823b582277d337722fccda39aa611fa38ad;
plan b3fdda3dddfc3cb2910aed60bbf25ca6cb8db769a397f601bab86ce2693ad62c.
Runtime качества данных/guard этим review не заявлен: это source-only
чтение, без AST-extract исполнения. Реальные cash/provenance пока pending.

Все замечания направлены автору и parent. ROOT/чужой source не менялся.
