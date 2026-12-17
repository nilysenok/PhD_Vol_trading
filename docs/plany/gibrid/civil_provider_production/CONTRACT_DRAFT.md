# Civil production adapter: pure contract, actual admission pending

17.12.2026. Только документы, source-code и искусственные metadata fixtures.
Final raw, closed forecast payload, Y, metrics и fit не открываются. Frozen
DEV/production/civil modules не меняются. Это проект конкретного provider
adapter, не новый learner, approval или численная production команда.

## Что переносится и чего недостаточно

`civil_provider_dev.adapter.replay` уже связывает fixed civil requests,
CivilProvider/immutable issue ledger, FrozenLJ/AnnualState и TeacherBank.
Его production перенос не может просто заменить dev endpoint: date-prefix
receipt timestamp в DEV — SIMULATED_REPLAY_CONTRACT, а не наблюдённый
исторический ingestion/version clock. Само наличие canonical S01 не даёт
право присвоить каждой строке своевременный receipt.

Новый provider module должен реализовать `origins`, `past`,
`receipts` для существующего `run_backbone`; candidate module остаётся
отдельным допущенным правилом. Подстановка identity learner запрещена.
Это устраняет заглушку через отдельную реализацию и её source-purpose
подпись, не через снятие guard или переименование DEV подписи.

## Фиксированный календарь — самостоятельно от observed data

Полный Cartesian product: каждый civil day в 09:00 Europe/Moscow,
зарегистрированные 17 имён в неизменном порядке, h={1,5,22}.
full: 01.01.2015–31.12.2025; T2019: 01.01.2015–31.12.2019.
Отдельный universe manifest/hash фиксируется до source-reader; список
нельзя выводить из будущей panel или presence. Праздник/выходной/current
bar/future finite Y никогда не отбирают запросы. Каждый ключ получает
immutable issue либо typed STOP; STOP не удаляет benchmark observation.

`calendar.py` исполнимо строит только эти metadata requests: full 204918,
T2019 93126. Оно не определяет торговые сессии, teachers или оценку.
Старый SOURCE_CLOSED_FORWARD_ORIGIN STOP остаётся историческим evidence;
после независимого принятия нового контракта собственный query-axis задан
конструктивно, но этим ещё не доказана доставка closed components.

## Конкретный backtest scope и отдельный historical ingestion claim

Применимые основания: Г-006 §18 требует заранее определённой адаптации,
проверки maturity и задержки меток; пункты карточки 8–9 требуют данных и
момента доступности. Они не требуют журналов конкретной машины за 2015.
`pair591.query` использует left searchsorted, то есть личные bars date<s;
DEV passport явно описывает date-prefix embedding end-of-bar-date.

Предлагаемый adapter scope — DATED_DAILYBAR_REPLAY_V1: фиксированный
canonical dailybar snapshot принимается известным строго до 00:00 Moscow
следующего civil day; для исходных строгих date cuts logical receipt=
end-of-bar-date, как в DEV. Условие сильнее «известен до09:00». Это явно условный backtest
доступности, не восстановленный historical receipt timestamp. Источник,
immutable snapshot/version и допустимость этой dailybar конвенции входят
в отдельную source-purpose подпись до final reader. Если исходный протокол
не допускает такую конвенцию, typed STOP по scope; не выдуманный timestamp.

Авторизация такого replay не доказывает first publication, отсутствие
исторических revisions или реальную ingestion к 09:00. Но отсутствие
машинного журнала само по себе не становится новым препятствием к этому
условному benchmark replay. Режим actual-ingestion возможен отдельно при
наличии receipt evidence, с иной явно подписанной availability policy;
этот проект не требует его вместо исходной dailybar конвенции.

## Receipt adapter и две временные границы

`past(s)` принимает только versioned receipts с available_from<09:00 s и
bar_date<s, сохраняет body/version hash, raw RV/jump binding и порядок.
Текущая дата не поступает в feature API. Duplicate того же receipt — no-op;
изменение потреблённой версии/late insertion до последнего bar — typed
global STOP. Не поддерживаем silently revised history или backfill.
Unknown arrival/completeness не превращается в «бар отсутствовал».
В dailybar replay known_at — логический clock принятой конвенции; в
actual-ingestion режиме — independently observed receipt clock. Смешение
этих двух типов запрещено, actual claim из simulated clock не следует.

На boundary cut сначала принимаются receipts строго до логического cut
00:00 Moscow и закрывается прошлый quarter; затем fit на этом префиксе;
позднейшие receipts до 09:00 обновляют raw state перед утренней выдачей,
но не параметры. Weekend запрос без нового bar не вызывает XP transition,
sample increment, refit/нормировку/новое обучение. Receipt advances state
ровно один раз независимо от query count. Cut и issue clocks различаются.

У sealed `run_backbone` API `provider.past(date)` нет аргумента часа. При
DATED policy это допустимо только потому, что все bars date<s считаются
известными уже до00:00 s, поэтому permitted raw prefix00 и09 буквально
одинаков. Adapter обязан иметь отдельные typed fit/issue clock audit records
и pure equality check; одинаковая дата не сама по себе clock proof.

Если позже принят actual-ingestion policy с arrivals00–09, такое равенство
не гарантировано. Тогда нужен НОВЫЙ router-wrapper, передающий FrozenLJ
constructor `view_at(cut00)`, а issue/state `view_at(s09)` по прежнему
schedule. Старый date-only driver не переименовывается в timestamp-aware
и не изменяется. Actual-ingestion wrapper не требуется условному dated
scope, когда его equal-prefix premise подписан и явно проверяется.

2014 prior history и XP warmup имеют свой source scope; они не являются
выдуманными ранними L_J forecasts и не заменяют immutable issue archive.

## Единственное расписание, собственный clock

Переносится frozen schedule 809d9da7c: full teacher 2015Q1–Q4, validation
2016; далее ежегодно Jan Y для 2017–2025. T2019 teacher 2015Q1–2017Q4,
validation 2018; отдельный annual Jan2019. XP prior/variance parameters,
level/contrast coefficients и нормировки fit на том же cut и frozen внутри
outer года. Raw hidden state причинно обновляется по новым receipts.

Это уже выбранная адаптация раз в 12 месяцев, а не новый выбор из 12/24
месяцев по outcomes. Срок обучения/окно/decay исходных kernels не меняются.
Mature validation2016/2018 допускается в следующий annual fit после
фиксации правил согласно §18; не в собственные прошлые validation fits.
Квартальные close внутри outer пополняют будущий bank, но не текущие β.

## Native teachers и точечный target

Teacher начинается с положительного immutable receipt самого personal
origin bar, known_at<cut. UNKNOWN не ABSENT_FINAL и не новый teacher.
Наличие origin проверяется только позднее для обучения; не для issuance.
При необходимости joint bank сохраняет прежний all17 PRESENT и v22<cut;
personal bank — прежнюю personal маску. D/n/weights и фиксированный M17
не увеличиваются от дополнительного civil request. Полнота старых native
teachers должна быть доказана, иначе parity STOP, не разрешённая потеря.

Target — RV h-й следующей личной сессии строго после origin, не средняя
RV за h дней. На native PRESENT origin это прежний index(origin)+h.
Session completeness/target-clock доказываются отдельными receipt IDs;
пропуск не сдвигает h молча. Обязательны собственная сохранённая выдача,
старые readiness/quality/IRAO exclusions, same-quarter maturity/purge,
target receipt до строгого cut. v_h=cut не допускается. Quarter закрывается
один раз; pending/cross-quarter не становятся позднее новыми old teachers.

Генерические Y/LJ teacher receipts проверяют immutable denominator; это
не замена native response: существующий contrast обучается Y/T0, level
использует свои XP/O/T0/R знаменатели из issue packets. Не восстанавливать
деноминаторы новым longer-prefix fit. Полные bank/source/parameter hashes
подписываются при каждом close/cut, target Y не входит в morning ledger.

## Closed channels: известный domain не означает civil coverage

Из принятого forward metadata: canonical версии HAR-J/LG/XGB имеют domain
full2017–2025 и отдельный test2019, source/version/h/target-ID mapping.
В numerical stream пока не разрешён read. LG h22 четыре missing keys,
k1 запрет и fit/HP/source-layer clocks остаются отдельными блокерами.

Нельзя вывести known morning domain из наличия export/finite Y или назвать
weekend/missing export DOMAIN_INELIGIBLE задним числом. Отдельный source
adapter обязан до payload read предъявить independently known usage
domain и delivery clock для каждого требуемого ключа. Внутри domain
отсутствие — EXPECTED_DELIVERY_FAILURE/STOP. Вне доказанного domain —
явно OUTSIDE_REGISTERED_DOMAIN, без подстановки fake early/current output.

Civil requests сами по себе не делают same-origin closed forecast известным
в 09:00. Предварительно lagged stream допустим лишь при отдельной карте,
с original origin/h/target semantics/known_at и одним stream всех controls;
этот проект его не выбирает. Нет нового fallback на own F/старый closed
после missing. Own F path/teacher bank не зависит от closed delivery,
чисел closed forecast/errors или source-domain mask. Composition отдельно.

## Следующие gates, а не численное final разрешение

1. Pure/static review контракта и нового provider source purpose; bound
   calendar/universe/schedule, positive teacher masks и all clocks.
2. Реализация на новых файлах: real receipt reader + quarter-boundary
   router + immutable issue/bank sink; source adapters без production stubs.
   Synthetic revisions/unknown/clock equality/annual transition fixtures.
3. Signed raw/session/availability source-purpose admission для точных
   ranges и явно условного DATED_DAILYBAR_REPLAY_V1, если он совместим с
   исходным benchmark. Машинные timestamps не добавляются как обязательный
   gate этого scope. Actual-ingestion claim требует своего evidence отдельно.
   DEV54 parity на raw2016/2018: все own values/state/features/teachers и
   denominators до любого final read; simulated parity не delivery proof.
4. Forward exogenous-source coverage на всех civil dates и требуемых
   2019–2025 ranges: нынешний bulk2014–2018 не объявлять полным forward.
   Source-only completeness/API audits не qualification модели.
5. Тот же qualified candidate 6/6 с rule SHA, registered production card,
   §7/G001–G005 composition compatibility, uniform certificate если выбран,
   actual closed domain/clocks/missing policy, отдельная independent review.
6. Только затем frozen final-source/read grant и sealed forecasts до label
   scorer; original final metrics/DM остаются самостоятельными gates.

HYBRID_COMPATIBILITY_PENDING, QUALIFICATION и FINAL_READ_AUTH не меняются.
CHECK: python3 -W error -m docs.plany.gibrid.civil_provider_production.pure
