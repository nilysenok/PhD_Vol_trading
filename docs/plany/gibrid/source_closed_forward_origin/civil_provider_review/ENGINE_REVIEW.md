# Civil PURE engine — independent seal review

Статус: PASS — только PURE static/synthetic seal. Никакого numerical/source/DEV/final admission.
Новые engine_*.py не импортируют реальный source/model/learner; старые sealed
модули не менялись. Actual read flags остаются false.

Структура соответствует предкритике: all civil mornings×17×3, immutable
canonical byte storage с отдельными seals, decoded copies снаружи, immutable
issued denominator, positive-evidence PRESENT без доказательства ABSENT,
branch isolation, exact h/target clock binding, target-date/quarter cutoff,
прежняя positive-target/IRAO маска, irreversible quarter close и fixed17
личные веса отдельно по h. Joint2014/native ready semantics не заменены
этим scalar engine и остаются обязанностью будущего adapter.

Первичная проверка primary engine_fixtures.py PASS, но независимые граничные
кейсы нашли три ремонта до seal; все три выполнены и повторены:

- Однопроходный arrivals iterator съедался проверкой all() до sorted() и
  молча терял положительные receipts. Нужно материализовать один раз либо
  явно отклонить schema; никакого UNKNOWN из потерянного входа.
- Из конечных положительных target/denominator получался ratio inf; также
  возможен underflow0. Для eligible teacher нужен finite-positive ratio
  либо typed absorbing STOP, без нового floor/clip.
- Generic rawreceipt не должен вводить value>=0 как источник PRESENT.
  PRESENT — доказательство наличия;0 и отрицательный payload не ABSENT.
  Target0 остаётся известным label и исключается лишь прежней маской обучения.

Окончательные проверки primary engine_fixtures.py и независимого engine_check.py
под -W error прошли. Primary fixture реально вызывает engine_regressions.check,
поэтому flags в ENGINE_RESULT проверены исполнением, а не только текстом.

Original manifests/SHA и первый traceback сохранены в STOP_ENGINE_BOUNDARY0.*.
Независимый engine_check.py покрывает эти случаи через публичные APIs,
включая denominator через IssueLedger.record, а не правку private storage.

Непроверенные реальные обязательства: version/available_from подлинного
источника, полнота personal session clock и before-cut evidence, исходные
native feature/ready/parameter/teacher masks и точный DEV54 oldgrid/civil
replay. Opaque toy hash, даже exact binding, не доказывает historical clock.
Прогнозы/метрики/сыройDEV/final этим шагом не читались и не разрешаются.

Точная seal-подпись: ENGINE_MANIFEST SHA256 `338f89177827539eb6fe086c3f7492aef7824db0d19208be7662b1c7b5b7d260`.
Все перечисленные размеры/SHA проверены независимо. engine_validation.json
фиксирует ту же подпись, read/import flags0, repaired boundariesPASS.

Допустимый следующий шаг — отдельная инженерная карта DEV adapter.
PURE PASS не разрешает даже DEV source read, не заменяет численную
oldgrid/civil parity и не даёт final/source/composition admission.
