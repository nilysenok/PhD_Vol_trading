# Независимая приёмка Т-011

G1 Точные формулы Т-009 и роли ставок.
CHECK: python3 docs/plany/trend/t011/peer/check.py control
EXPECT: независимые original17/calendar показатели контроля131 совпадают с сохранёнными; MAIN и TRAIN ставки раздельны, SHA проверены.
EVIDENCE: pending

G2 Остановка различает15 и16.
CHECK: python3 -m pytest -q -p no:cacheprovider docs/plany/trend/t011/peer/test_peer.py
EXPECT:15 не останавливает,16 останавливает; границы включительны; округление таблицы не меняет счёт.
EVIDENCE: pending

G3 Проверка будущих TRAIN51–59 без новых моделей.
CHECK: python3 -m pytest -q -p no:cacheprovider docs/plany/trend/t011/peer/test_peer.py
EXPECT: независимые метрики/coverage/bootstrap и известные ответы; full-month sequence, circular3, PCG64(131), lower sorted[166]; пока реальные новые кандидаты не запускать.
EVIDENCE: pending

G4 Область и воспроизводимость.
CHECK: python3 docs/plany/trend/t011/peer/check.py control
EXPECT: только сохранённый131/код/разрешённыйTRAIN; RAW/newmodels/git0, запись толькоpeer/.
EVIDENCE: pending
