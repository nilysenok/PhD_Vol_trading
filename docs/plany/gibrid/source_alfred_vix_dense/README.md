# Dense VIX/VXV collector: подготовка без разрешения сети

Frozen contract:1152origins,2304series-vintage keys,2 точных pilot reuse,
2302 новых запланированных запроса. Signed method/pilot files не меняются.
Новых historical quotes, model/RussianY/fit/scoring здесь нет.

## Offline команды

    python3 -W error -m docs.plany.gibrid.source_alfred_vix_dense.synthetic
    python3 -W error -m docs.plany.gibrid.source_alfred_vix_dense.cli

Первая команда упражняет artificial fixtures и проверяет 2signed reuse
временной копией; реальный socket.connect заблокирован. Вторая проверяет
план/code digest и не создаёт collection. SYNTHETIC_REPORT.json фиксирует
результат. Все production+synthetic модули входят в code digest.

## Runtime и durability

Сначала HTTP200/request URL=final URL/application-csv/size/exact vintage
header. Только после этого разбирается CSV remainder; все даты/window/
уникальность/сортировка проходят до Decimal. Необычный zero/negative
сохраняется в rejected response для диагностики, не становится NA.
Current-header fallback останавливает всю пару до следующей даты.

По каждой key неизменно сохраняются intent ДО transport, raw body,
raw headers локально и public result без Set-Cookie/Set-Cookie2.
Worker пишет result даже при transport exception. IncompleteRead.partial
сохраняется до cap8001 вместе со status/headers/error; полный reported
partial length/hash фиксируются отдельно. Бюджет считает максимум captured
и reported partial bytes, даже если capped prefix короче. Неэкспонированные
API bytes при иных read errors неизвестны и не объявляются сохранёнными. Graceful SIGINT/SIGTERM
ставит stop flag, дренирует только текущую pair, затем завершает run.
Hard kill может оставить intent без result: это NO_COLLECTION_INFLIGHT,
автоматический повтор запрещён. После restart accepted body/SHA/intent
сверяются повторно. Оригиналы/rejected записи не перезаписываются.

Две workers, ровно одна дата в полёте; checkpoint каждые 26 дат.
8000 байт accepted body, sentinel read 8001 при oversize; бюджет 2 МБ
считает все bodies, включая failed и reuse. Перед каждой pair зарезервированы
16002 байта. Timeout 30s относится к socket operations, не гарантирует
абсолютный wall-clock всей пары. Retry и redirects отсутствуют.

MetadataArchive.state требует ТОЧНЫЙ vintage=origin−2 из frozen grid.
Отсутствие результата/незавершённый intent — исключение IncompleteCollection,
не provider NA и не carry более старого snapshot. Provider NA и empty
имеют разные статусы. Last-finite trace относится только к тому же
verified snapshot и не меняет latest-row NA в known. model_states отказывает.

## Отдельное будущее разрешение root

Сейчас никакого network admission файла нет. Даже independent preparation
review не запускает HTTP. Для будущего запуска потребуется JSON root:

- scope: DENSE_VIX_ASOF_2014_2018_SOURCE_ONLY;
- network_admission:true, source_model_admission:false,predictor_admission:false;
- request_plan_sha256,code_digest,review_sha256;
- root_commit:40hex, содержащий byte-exact code+plan+independent review.

Точная review path: source_alfred_vix_dense_review/validation.json.
Ожидаются passed:true,collector_preparation_passed:true,
network_collection_authorized:false,source_model_admission:false,
predictor_admission:false,code_digest,request_plan_sha256.
Admission проверяет review SHA/состав и git-show всех sealed source files,
плана и review на root_commit. Commit обязан входить в историю HEAD;
последующие посторонние commits допустимы только при неизменных bindings.
Незакоммиченный либо изменённый код/план/review блокирует сеть.

Будущая CLI форма после отдельного решения (НЕ выполнялась):

    python3 -m docs.plany.gibrid.source_alfred_vix_dense.cli --collect --network-admission /path/to/root_grant.json

Для публикации будущего work включать intents/results/bodies/checkpoints;
local_headers сохраняются локально вне git. Public results содержат SHA
raw headers для linkage. Сеть и source-model/predictor admission раздельны.
