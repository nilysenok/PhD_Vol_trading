# PURE engine: refinement after independent civil precritique

17.12.2026. Старые BLUEPRINT/pure proofs сохранены. Этот документ уточняет
их обязательный ABSENT_FINAL до более слабого positive-only контракта:
UNKNOWN никогда не называется ABSENT и не обучает до positive receipt.
No raw/final reads, new fits, forecast formula/HP changes или DEV admission.

## Модули и API

- engine_ledger.py: Request, IssueLedger.record/get/entries/digest. Issue
  сохраняется при фактической выдаче, с hex denominator, branch/origin/i/h,
 09:00 timestamp, immutable feature/state/source/parameter hashes и ready.
  Teacher не вычисляет denominator заново. Exact повтор idempotent;
  изменение любых bytes — STOP. Наружу выдаётся frozen Issue/read-only map;
  Storage — private immutable canonical bytes; returned Issue — отдельная
  frozen copy. Full checkpoint verify выполняется перед morning request
  batch и teacher fit. Append не пересериализует весь прежний ledger;
  тот же key с новыми bytes всегда STOP. Мутация returned object не может
  изменить старый denominator. Private storage tamper ловится checkpoint.
- engine_provider.py: CivilProvider(branch,names17,start,stop).open_day(d,
  arrivals) создаёт ровно51 request для каждого civil day подряд, независимо
  от current bar/target/benchmark. Каждый request до следующего дня должен
  иметь OK issuance или typed STOP. Модель здесь отсутствует: seal принимает
  уже выданный denominator и provenance, не вычисляет новый forecast.
- BarReceipt(day,i,value,version,body_sha256,available_from) immutable.
  Raw payload finite-only: zero/negative допустимы как PRESENT. Positive
  receipt означает evidence of existence, не знак value. Arrivals iterator
  материализуется один раз, до schema validation и sorting.
  before-09 strict UTC clock; local bar_date<origin; exact duplicate no-op;
  same value с новым version/hash, late insertion и revision — STOP.
  Receipt storage также immutable canonical bytes; view — отдельные copies.
  Весь arrival batch валидируется до new requests; ошибка откатывает batch
  и блокирует provider. view/present не угадывают отсутствующие sessions.
- engine_teachers.py: TeacherMaterializer.close(quarter,cut,packets) сначала
  проверяет positive PRESENT, sealed OK/ready issue; затем прежние maturity
  target_date<cut и target_date<=origin-quarter-end, positive target и IRAO
  defect exclusion. UNKNOWN/pending labels не учат. Quarter close irreversible:
  cross-quarter или не полученные тогда teachers позднее не добавляются.
  Cut — ровно00:00 Moscow первого дня следующего квартала, не выбираемый
  после receipts момент; соответствует старому date-only quarter boundary.
  Только у уже выбранного eligible teacher ratio обязан быть finite и >0;
  overflow inf/underflow0 дают absorbing STOP до append, без floor/clip.
  rows() содержит immutable old issue/target/source-clock hashes и ratios.
  weights(h) =1/(17*n_i,h), отдельно по h, при n_i,h=0 строк и деления нет.

Новый слой не переписывает native learner. Sealed own_lj_prod_bank уже
задаёт quarter discard, immutable denominator и personal ready semantics.
Он требует model-specific arrays и date-only receipt packets и не проверяет
positive origin/09:00/version clocks. Поэтому его модельный класс сюда не
подставляется как fake learner; здесь реализована независимая input/ledger
оболочка с теми же personal rules. Будущий DEV adapter передаёт неизменённые
native ready/feature/parameter/denominator outputs. Joint bank2014 и любые
additional source/path masks остаются в своём прежнем native adapter;
этот engine не объявлен заменой их joint maturity rules.

## Session-clock обязанность не скрыта

TargetReceipt не ищет h-ю строку среди неполных observed bars. Caller должен
предъявить independently admitted session-clock metadata, привязанную к
точному (branch,origin,i,h,target_date), и target-body hash доступного bar.
Default clock admission пуст, поэтому без proof close получает STOP.
Один общий hash нельзя переиспользовать на иную target date/h: membership
проверяется по binding. Наличие такого opaque hash в искусственной fixture
не доказывает completeness исторического session stream. Реальный источник,
receipt clock и final adapter по-прежнему не реализованы/не допущены.
Target — точечный RV_h, не среднее/сумма будущих h дней. Нужен прежний
session rule; target-date provenance не подаётся feature API.

## Проверки и предел утверждения

`python3 -W error docs/plany/gibrid/source_closed_forward_origin/civil_provider/engine_fixtures.py`

Fixtures содержат только придуманные integer bars и opaque toy hashes:
all-civil requests; extra weekend UNKNOWN; partial personal origin;
побайтно одинаковые старые sealed issues и native teacher bank; fixed17
weights по h; future-value perturbation не меняет прошлые issue bytes;
UTC/Moscow09:00 и strict available_from; current/future bar, late insertion,
revision/newversion/newhash even samevalue; denominator/ledger mutation;
unproved session clock, target-h binding и irreversible quarter close.

Это инженерная синтетика, не фактическая DEV parity. Старый pure.py оставлен
как ранний theorem fixture. Новая проверка реально хранит denominator в
ledger и не вызывает snapshot на fit. Финальный source/learner отсутствует;
ни final reads, ни DEV adapter этим шагом не разрешены. Следом — независимый
static seal и отдельное разрешение root на DEV adapter/parity; final закрыт.


Independent regression repair (до static seal): one-pass arrivals раньше
исчерпывались all(); теперь tuple materialization once. Generic receipt
sign-mask убрана: presence подтверждает существование bar, а прежняя
positive-target quality применяется только в teacher. Finite denominator
не гарантирует finitepositive ratio, поэтому проверяется само выбранное
отношение с absorbing STOP и без частично добавленных rows. Новые pure
regressions воспроизводят generator/zero/negative/overflow/underflow.
