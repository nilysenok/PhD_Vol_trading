# V2 controlled recovery — HTTP пока запрещён

Старый ledger/STOP не меняются. Точная сетка остаётся 2304unique keys.
OLD_SEAL.json фиксирует все старые file names/hashes и обаSTOP файла;
проверяются не только прежние hashes, но и отсутствие новых old intents/tmp.

## Точный состав

- Старые 372outcomes:371ACCEPTED (369network+2reuse),1REJECTED.
- Новый ledger получает ТОЛЬКО 371accepted body/result/intent byte-for-byte.
  SEED_LINKAGE.json связывает каждую копию с подписанным old seal.
  Raw cookie headers не копируются и остаются локально в старом ledger.
- Новый schedule1933keys:1CONTROLLED_RETRY_ONCE(VXVCLS_2015-03-02)
  и 1932NEVER_ATTEMPTED. Ни один старый accepted key не запрашивается.
- Общий максимум network attempts2303=370old+1933new; включая 2reuse
  всего 2305attempts при 2304required unique keys. Первый rejected не стирается.

## Явное resolution и остановка

RESOLUTION_AUTHORITY.json до сети связывает исходный rejected result SHA
с единственным разрешаемым attempt2. После ответа append-only
resolution/attempt2_outcome.json связывает oldfailureSHA/newresultSHA/bodySHA.
Только прошедший прежние runtime gates retry становится resolved.
Отсутствующее/искажённое outcome либо незавершённый intent — STOP без повтора.
Fresh records обязаны иметь attempt1 и previous_failure=null.
Если retry опять неудачен, следующий fresh key не запускается.

Результат не переименовывает старый URLError в DNS/TLS/timeout.
Нынешние DNS и verifiedTLS были успешны, но не восстанавливают старыйreason.
Один TLS handshake был единственным разрешённым diagnostic контактом;
HTTP при подготовке 0. Не исполнялись JS/cookies/UA overrides.

## Бюджет и прежние gates

Предел 2 МБ — все collection attempts: seeded accepted bodies считаются
один раз, oldrejected observed bytes добавляются как inherited baseline,
все новые failed/partial bytes тоже учитываются. Actual baseline107581 байт,
oldrejected bytes0; synthetic проверяет также ненулевой oldreject.
Семантика старых accepted values, header/date/window/finite+NA/URL gates
не меняется: V2 импортирует подписанные V1 modules без их правок.
2workers,26date chunks,30s,no redirects/autoretry сохраняются.

V2 transport добавляет только structured reason_type/reason_errno/
reason_detail (без control chars/credential fields, максимум 300 символов)
и гарантирует response/HTTPError close. Partial read остаётся прежним.

## Сетевой gate

Нужны independent preparation review, root commit и НОВЫЙ root grant.
Старый grant не подходит. V2 ожидает scope
DENSE_VIX_ASOF_2014_2018_CONTROLLED_RECOVERY_V2; network_admission=true,
source_model_admission=false,predictor_admission=false;original_request_plan_sha256,
recovery_plan_sha256,old_seal_sha256,original_failure_result_sha256,
controlled_retry_key,max_new_network_attempts=1933,max_total_network_attempts=2303,
code_digest,review_sha256,root_commit.
Review validation должна иметь passed/recovery_preparation_passed=true;
network_collection_authorized/source_model_admission/predictor_admission=false,
code_digest,recovery_plan_sha256,old_seal_sha256,original_failure_result_sha256.
Byte-exact code/plan/seal/review проверяются git-show на root commit ancestorHEAD.

Offline команды:

    python3 -W error -m docs.plany.gibrid.source_alfred_vix_recovery.synthetic
    python3 -W error -m docs.plany.gibrid.source_alfred_vix_recovery.cli
    python3 -m docs.plany.gibrid.source_alfred_vix_recovery.cli --seed-only

Будущая CLI форма после отдельного решения (НЕ исполнялась):

    python3 -u -m docs.plany.gibrid.source_alfred_vix_recovery.cli --collect --network-admission /path/to/NEW_ROOT_GRANT.json

No model/RussianY/fit/full scoring/839 modifications. Source-model false.
