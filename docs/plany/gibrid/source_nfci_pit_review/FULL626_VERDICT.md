# PASS: полный сбор 626, без расширения модельного допуска

Независимо проверены ровно 313 Friday vintages 2014–2019 для обоих
рядов: 626 CSV, 51392 байта, 1878 конечных чисел, NA нет. Exact keys,
официальные single-series URL, заголовки версий, SHA256, observation
окна и условный D+2 clock прошли. Сохранены 1625 отрицательных,
248 положительных значений и 5 нулей. Парные опасные запросы не входят
в collection; неполная коллекция не подменяется provider NA.

Пересчитаны все 624 соседних сравнения vintages; в 512 менялись общие
observation dates. Независимо совпали 3448 ранних origin states и
44 сводки покрытия; читались только даты прежних prefix, без Russian
Y/RV/fit/score. Также совпали четыре контрольных окна исходного пилота
для двух рядов и все 626 source-only typed states.

Две ошибки 502 не входят в принятые CSV. Проверены сохранённые тела
и hashes отказов, metadata попыток, те же URL, successful attempt2,
ссылка accepted record на failure SHA и интервалы не менее 60 секунд.
Решения root об однократных повторах задокументированы вне численных
данных и согласуются с сохранённой lineage. Автоматический retry или
обход авторизации этим аудитом не предполагается.

Public metadata и failure JSON не содержат удалённых cookie headers;
локально подтверждено exact redaction-only равенство исходным JSON.
Публичная повторная проверка не требует raw originals/failure JSON.
Реальный запрет их чтения при проверке также прошёл.

Содержимое старых public153 и public_early520 совпало с соответствующими
подмножествами полного immutable manifest. Их hashes и ранний admission
не изменены. Разрешение source-model остаётся строго DEV2016/2018 и
max origin 29.12.2018. Данные 2019 допускаются здесь только как source
collection, а не как модельный вход. Predictor admission остаётся false.

CHECK:
`python3 -m docs.plany.gibrid.source_nfci_pit_review.full626_audit --check`
EVIDENCE: full626_collection_validation.json, passed=true,
source_model_admission_2019=false, predictor_admission=false.

Первый независимый проход остановился на точном сравнении Decimal
разницы 0,01 с опубликованной binary-float разницей, отличающейся
на округление порядка 1e-16. Для производных float-таблиц задан допуск
1e-14 absolute/1e-12 relative; целые counts, raw CSV hashes и source
keys сверяются точно. Никакие исходные данные или source contracts
не менялись, прогнозные допуски этим не ослаблялись.

Для публичного CHECK нужны также безопасные derived CSV:
weekly/adjacent_revisions.csv, weekly/origin_states.csv,
weekly/origin_coverage.csv и уже проверенные пилотные CSV. Raw headers
и pre-retry manifests с cookie metadata публиковать не требуется.

После root-проверки исправлены три lifetime-дефекта CSV-reader: файлы
adjacent_revisions/origin_states/origin_coverage теперь читаются внутри
with open. Числа и подписанный validation JSON не менялись. Повтор
с -W error и одновременно запретом чтения raw metadata прошёл без
ResourceWarning; результат совпал с прежним validation JSON.
