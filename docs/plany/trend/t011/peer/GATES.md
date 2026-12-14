# Независимая приёмка Т-011

G1 Точные формулы Т-009 и роли ставок.
CHECK: python3 docs/plany/trend/t011/peer/check.py control
EXPECT: независимые original17/calendar показатели контроля131 совпадают с сохранёнными; MAIN и TRAIN ставки раздельны, SHA проверены.
EVIDENCE: actual f0a2ed/a6fde8 exit0, контроль131 JSON SHA d5c9d5878d0a830c3eb4aec279aa2108902cd795ceda04577bacb3dedd386797; все16 сохранённых метрик совпали≤1e−10,15passed/stopFalse. Формулы/ролиRF в FORMULAS.md; TRAIN snapshot byteexact ef0bda75… локальноpeer/.

G2 Остановка различает15 и16.
CHECK: python3 -m pytest -q -p no:cacheprovider docs/plany/trend/t011/peer/test_peer.py
EXPECT:15 не останавливает,16 останавливает; границы включительны; округление таблицы не меняет счёт.
EVIDENCE: actual fab582 exit0:9syntheticPASS. Exact16stops,15doesnotstop, отображаемое16.40 при фактическом16.4−1e−8 не проходит; nonfinite отказывается.

G3 Проверка будущих TRAIN51–59 без новых моделей.
CHECK: python3 -m pytest -q -p no:cacheprovider docs/plany/trend/t011/peer/test_peer.py
EXPECT: независимые метрики/coverage/bootstrap и известные ответы; full-month sequence, circular3, PCG64(131), lower sorted[166]; пока реальные новые кандидаты не запускать.
EVIDENCE: actual fab582 exit0:9syntheticPASS включая independent scalar circular-bootstrap reference и synthetic in-memory51ABC. Покрытие48/36месяцев,3бумаги проверено; реальные parquet новых кандидатов этим агентом не открывались. Параллельно появившиеся51/52.json принадлежат запуску родителя, не изменены.

G4 Область и воспроизводимость.
CHECK: python3 docs/plany/trend/t011/peer/check.py control
EXPECT: только сохранённый131/код/разрешённыйTRAIN; RAW/newmodels/git0, запись толькоpeer/.
EVIDENCE: actual a6fde8 exit0; только сохранённые131 S3/S4 с фиксированными SHA и закрытые ставки. Все новые файлы находятсяpeer/, git/.claude/главная/торговые правила не изменялись. RAW/newmodels0.
