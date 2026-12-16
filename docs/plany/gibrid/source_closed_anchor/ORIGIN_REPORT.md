# K14_QUARTER: сетка ключей полна, source-clock остаётся блокером

По S01 прочитаны только date,ticker за 2014–2018. Целевые значения,
текущая RV, forecast values, признаки и closed fit не читались/не запускались.
Независимо от архивов K14 построена union-date ось × фиксированные 17 имён;
затем выбраны 2015Q1–2016 и 2018. Получены 12852 request keys, их SHA256:
def7c34a248faa12b6cfb772ad89503eb598031d7bcc293d4f96a7cd239eb091.
Это календарная reference axis для scope проверки, не прогнозный признак
и не доказательство first-publication каждой торговой даты.
Ни presence/значение будущейRV, ни дата текущей будущей цели не участвовали
в генерации request grid. Исторический личный date/ticker calendar сохранён
только для описания gaps, не для отбора бумаг в request.

## Конкретная known/missing таблица

Обе ветви OPORA/OPORA_T2019 дали одинаковый результат для каждого h.
Полные 72 строки по кварталам/ветвям/h: known_missing_table.csv.
Построчная typed таблица: origin_key_status.csv.

| Request scope | Grid keys | Fit metadata h1/h5 | Fit metadata h22 | Явный no-anchor | Missing после старта |
|---|---:|---:|---:|---:|---:|
| 2015Q1 |1003|0|0|1003|0|
| 2015Q2 |1037|0|0|1037|0|
| 2015Q3 |1122|0|0|1122|0|
| 2015Q4 |1088|1088|1024|0|0|
| 2016 |4284|4284|4284|0|0|
| 2018 |4318|4318|4318|0|0|

У h22 в 2015Q4 отдельно 64 IRAO имеют explicit malo_par, не missing key.
2015Q1 содержит 10 personal-calendar gaps IRAO, все до первого source
anchor; request grid их сохраняет. Это не availability mask и не fallback.
На 2016/2018 все 17 бумаг присутствуют на каждой union-date без gaps.
Статус KNOWN_FIT_METADATA требует существующий key, n_train>=250,
prichina пусто. Это подтверждает архивную metadata, а не значения f.
Любой key missing после первого якоря либо необъяснённая metadata имеет
STOP. В данном scope таких случаев 0; это не правило заполнять пропуски.

## Что именно устранено

Хотя исходный exporter выбирал row grid по finite будущей цели,
внутри заранее заданной 2016/2018 reference grid никакие request keys
фактически не потеряны. То есть target-conditioned exporter не сократил
эти ключи. Полнота ключей не доказывает first publication, значения,
утреннюю feature availability или неизменённость closed алгоритма.

## Отдельный source-clock, по первичному коду

LG/models_v2/gl3v/lgbm_nh/panel.py::prepare не сдвигает date.
har.py::regressors использует RV_t,J_t и rolling mean, включающее t;
feat_shift=0, явного past-only сдвига RV/J здесь нет. Поэтому для G006
утреннего origin перед барами t доступность этих current-date inputs
не доказана. Старый contract отдельно допускает same-date closed forecasts
при provenance; K14_QUARTER не идентичен closed годовой версии и такого
освобождения автоматически не наследует.

Past-only RV prefix не позволяет подтвердить current RV_t/J_t. Поэтому
численные past masks здесь не открывались: это не снимет данный blocker.
Прогноз не переносился на следующий origin, его horizon/target не менялись.

Результат: anchor-key-grid PASS; feature-clock NOT_PROVEN;
exact_closed_early_identity=false; forecast_values_admitted=false.
Нельзя подключать числовой источник на основании этой таблицы.
Для следующего решения нужен первичный timestamp/export contract,
объясняющий дату готовности K14_QUARTER; новый fit/replay не предлагается.

CHECK: python3 docs/plany/gibrid/source_closed_anchor/origin_gate.py

Независимый reserve dictionary-join PASS: source_closed_anchor_review/
ORIGIN_VERDICT.md. Сверены 12852 grid keys, 77112 typed statuses,
72 summaries. Feature-clock и forecast admission остались закрытыми.
