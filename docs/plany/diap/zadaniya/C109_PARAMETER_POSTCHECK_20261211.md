# C109 — bounded parameter publication и readonly postcheck

Обязательны CLAUDE/polnota целиком, GATES до правок, четыре прохода.
Причина уже установлена в c109_publisher_integer_investigation.md:
campaigns.parameter promoted to float64 после sparse concat;
значения150000.0 точны, model JSON/gain corruption не установлены.
Оригинальные OUT/FAIL/log/R/proof/source snapshots неизменны.

Author c102_author: только c109_persistence.py в отдельном fix window,
новые state/c109_parameter_author_GATES.md и author verdict.
Checker c107_semantic: новые postcheck_c109_parameter*.py,
tests/diap/test_postcheck_c109_parameter.py, добавочные regression
tests в test_c109_research.py, свои GATES/design/proof/verdict.
Никто не меняет чужую реализацию/старые assertions и не коммитит.

## Сначала RED и дизайн, затем разрешение узкой правки

Checker воспроизводит populated+empty17ticker execution→publication
→Parquet type RED на текущем publisher; all-empty/multiple-empty,
fractional/nonfinite/bool/out-of-int64 negatives. Никаких real fits.
Author согласует минимальный bounded integer parameter fix, включая
postconcat границу; не удалять поле и не ослаблять exact reader.
Рабочий source140 не менять до named RED и отдельного root fix window.
C107/C110/frozen helpers не трогать. Root проверяет отсутствие
fix-path в135bindings живого R110 перед разрешением.

## Postcheck: сначала архитектура для fresh review

Нужен строгий readonly аудит ORIGINAL own/author actual artifacts
без нового R/fit/ETL/strategy и без исправления исходных OUT.
Исходный строгий compare остаётся FAIL, не переписывать его статус.
Предложить один явный canonical-view adapter: только известное
bounded campaigns.parameter, finite integral binary64 exact и SAME
integer value из rule/manifest/opportunity/model-fit evidence.
Никакой общей конверсии других полей, изменения моделей/цен/позиции/
денег, tolerance, source/time/IDs или пропуска semantic checks.

Допустим отдельный in-memory logical view с сертификатом всех
изменений TYPE, исходных SHA/rows/IDs/authoritative integer witnesses.
Чтение original bytes и вся integrity/teacher/model/action/book/W5/
14view/238array/metric comparison сохраняются. Новые production
RUN_SUCCESS/скопированные lifecycle или переписанные manifest запрещены.
Сначала план/точные existing API/invariants root и fresh reviewer;
не реализовывать adapter до одобрения архитектуры.

Негативы adapter должны отвергать wrong/fractional/nonfinite/missing/
bool/large-unsafe/mismatched-authority values и любое другое поле.
Original strict rejection сохраняется тестом; canonical view не
объявлять ORIGINAL schema PASS. Это типизированная проверка
эквивалентного содержимого, не финансовый пересчёт/обход правил.

После RED/fix и targeted qualification root лично один раз запускает
полный CURRENT fake producer с новыми sparse cases, source/facts/env
before==after. Не дублировать full13min волны без новой причины.
Любой future R109 требует новой source/proof/GO; старый proof
после publisher fix не даёт нового RUN. Actual financial reruns=0.
