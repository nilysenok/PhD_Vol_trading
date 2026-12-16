# Signed support export 837

Код зафиксирован root в 9c9699296. Формулы не меняются. До отдельной
подписи/коммита source520 реальные input/support не запускались.

## Структура

early_837 содержит 54 dev NPZ и q0_source.npz; manifest.json подписывает
их array dtype/shape/SHA. Главные имена точно прежние 54:
full: 2015Q1–Q4, 2016; T2019: 2015Q1–2017Q4, 2018; h=1,5,22.
Лишний файл в early_835 запрещает чтение любого NPZ до исправления.

Сохранённые старые поля: names; train_s/v/i/z/r/LJ/B,
train_r_source_Y_over_B, train_pathvalid; query_s/z/LJ/valid;
target_anchor. Все shape/dtype/arraySHA проверены по frozen835manifest
до использования. train_r=Y_h/L_J_h, v содержит все три h; target_anchor
обязан совпасть с h имени файла. Новые поля h и cut явно сохранены.
Исторический Y_h для независимого аудита восстанавливается из S01,
не из текущих query targets; в export текущего Y нет.

С общими source-полями prefixes train_/query_:

- source_known: (n,), оба индекса конечны;
- source_value и q: (n,2), порядок NFCI, ANFCI;
- c: (n,3), фиксированный age/calendar basis;
- source_vintage, source_earliest_origin: (n,), datetime64[D];
- source_observation: (n,2), datetime64[D];
- source_body_sha: (n,2), U64;
- source_observation_age: (n,2), source_vintage_age: (n,).

n означает число paired train rows либо текущих origin t. Source
одинаков для всех имён одного origin, но разные имена имеют разные
зрелые paired rows. Source известен на train_s, не на v или cut.
Неполученная exact required Friday — STOP; настоящий provider NA
оставляет unknown. q/c unknown — NaN, source age missing — −1/NaT.

train_common — pathvalid ∩ historical source-known, общая библиотека.
query_common(t,17) — старый query_valid ∩ current source-known.
Это input-known, не финальная готовность всех пяти ядер.

## Прогнозы и численные поля

Порядок всех пяти голов N,A,V,M,K. forecasts: (5,t,17), положительные
готовые выдачи либо общий L_J fallback. stats: (t,17,12):

    0..4: ESS_N, ESS_A, ESS_V, ESS_M, ESS_K
    5: M temperature
    6: V physical mass (сумма весов)
    7: donor count
    8: distinct source Friday count
    9: distinct pair q count
    10: actual common ready, 0/1
    11: число clipped голов

Отдельные mass/mu/capped имеют shape (5,t,17). mass — физическая
ненормированная сумма всех пяти весов; mu — uncapped posterior mean;
capped — фактический cap ±0.5. weights_known(t,17) означает, что
геометрия и M matching определены, даже если итоговый ESS недостаточен.
mu вычисляется только при actual ready. Cold/unknown mass и mu могут
быть NaN; false cap не считается доказательством вычисленного mu.
При невозможном M или недостаточной общей поддержке все головы L_J.

q0_source.npz хранит q0 и все 52 Friday 2014/104 source states с
известностью, NA и SHA. q0 проверяется на точное равенство исходному
metadata_manifest; не пересчитывается по поздним данным.

personal.csv: 918 name/block/h строк, actual rows/updates/readiness,
раздельные V/A, V/M, V/K counts, q/c min/max, affine ranks/residual.
support.csv: 54 блока; gate.csv: 6 branch/h. Ни один файл не содержит
новую текущую QLIKE/RMSE/MAE. Support PASS не является quality PASS.

manifest дополнительно фиксирует source admission/manifest/LINKAGE,
card/protocol, signed835manifest, каждый старый NPZ и кодовые SHA
queue837/input837/screen837/queue831/screen831/interface. Перед input
код, карта, admission и public source manifests должны совпасть с HEAD.

## Callback после source commit

Только после сообщения root о committed source520 verdict:

    python3 -W error -m models_v2.gl3v.gibrid.screen837 --preflight
    python3 -W error -m models_v2.gl3v.gibrid.screen837 --support
    python3 -W error -m models_v2.gl3v.gibrid.screen837 --support --check

Затем независимый source/native h audit, все веса/mu/cap/выдачи и
918 personal/6 gates. До него quality/scorer не запускать. Текущий
source predictor_admission:false сохраняет этот отдельный барьер.
