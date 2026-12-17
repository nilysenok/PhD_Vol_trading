# Concrete civil-morning provider: один контракт до реализации

17.12.2026. Только math/source-code scope и чистая синтетика. Ни final raw,
численных closed forecasts, outcomes, fit, quality или H152 изменений.
Это конструктивное устранение календарной зависимости, не снятие admission.

## Requests и фильтрация информации

Для каждого гражданского дня d внутри registered branch interval, независимо
от торгов/праздников/будущих Y, в 09:00 Europe/Moscow создаются requests
(d,i,h), i — прежние фиксированные 17 имён, h∈{1,5,22}. Origin=d означает
**этот morning issue**, не прошедшую свечу. Запрос и результат/STOP записываются
append-only. Ни benchmark membership, ни наличие сегодняшнего bar, ни
future target availability не выбирают issuance. История до начала branch
и boundary fit расписание остаются прежними annual/quarter правилами.
Native full branch requests: 01.01.2015–31.12.2025; T2019 branch:
01.01.2015–31.12.2019, с branch-isolated warm/validation/outer banks.
Ранее подписанная nuisance-bank2014 на B остаётся отдельной training
подготовкой, не выдаётся за head forecast и не меняет свой origin scope.

Информационная фильтрация F_d включает только observations/source states
с независимым available_from < issue_timestamp(d). Raw observation имеет
bar_date, ticker, immutable version/hash и available_from. Для native raw
path дополнительно bar_date<d. Позднее исправление не переписывает прошлую
выдачу или teacher denominator. Дубликат того же bar/hash — no-op; исправление уже потреблённого bar
или поздняя вставка раньше последнего потреблённого personal bar — STOP.
Provider не поддерживает revisions/reordering. Текущая canonical S01
реконструкция сама по себе не доказывает first delivery/version clock.

provider.origins(q) — все civil dates квартала. provider.past(d) — только
разрешённые receipts до 09:00 d с bar_date<d, сортировка по personal date.
State advances **по новым наблюдениям**, ровно один раз на bar/version;
не по числу requests и не по elapsed civil days. Weekend requests без
новых bars не добавляют нулевые RV, не делают XP transition, не увеличивают
fit/sample counts. Native date/query covariates могут меняться в extra
выдачах, но их вычисление не изменяет fitted coefficients или bank.
Если обязательный receipt/version clock неизвестен — запрос сохраняется,
но выдача имеет typed STOP_EXPECTED_SOURCE_DELIVERY_FAILURE. Это не новый
положительный forecast/fallback и не исключение из старого scoring index.

## Native feature clock: проверено по коду, без значений

pair591.query прямо допускает exogenous axis/no row at s и использует
searchsorted(axis,side=left): B/A/C/J построены по bar_date<s. screen831.paths
аналогично берёт end=searchsorted(s); own production state._validate требует
весь prefix.date<origin. Dev equality own-LJ подтверждает именно эту raw
цепочку. Для неё civil morning расширение не требует переименования s.

Это НЕ универсальное утверждение о closed HAR-J/LG/XGB. Их nominal date
может означать as-of текущего закрытого bar; наличие RV_s в design делает
его недоступным в 09:00 s. Для любого нового native/source feature нужна
явная code lineage и available_from. Обнаружен RV_s/current-day feature —
STOP morning parity, не rename date, не shift h и не незаметный lagging.

## Target сохраняет h и не требует будущего календаря при issue

Определить T_h(d,i) как h-ю личную наблюдаемую target-session **строго позже**
гражданской даты d, с прежней session/quality definition. Будущий target
не известен утром; это receipt/label metadata после созревания.
Для benchmark origin, на котором личный bar d существует, pair591.labels
использует index(d)+h — ровно тот же T_h. Никакого изменения h на этой
подвыборке. Для неторгового civil day правило тоже однозначно: отсчитывать
от первой последующей личной session. Эти extra labels не добавляются в
native teacher bank по правилу ниже. Unknown target на конце префикса —
pending; не future-selected row deletion и не fabricated target date.

## Teacher eligibility: исключаем дополнительные requests по origin status

Нужен отдельный observable settlement stream origin_status(d,i): PRESENT,
ABSENT_FINAL или PENDING, с known_at/hash. PRESENT подтверждается receipt
самого bar d, без чтения его будущего target. ABSENT_FINAL требует
подписанного окончательного daily session/status уведомления; отсутствие
строки само по себе не является доказательством absent. Эти статусы никогда
не блокируют morning request; они используются только позднее для обучения.

На каждом native fitcut teacher допускается только при PRESENT origin_i,
known_at<cut и неизменённых прежних maturity/quality/path/source правилах;
собственный issued denominator для (d,i,h) сохраняется immutable. Warm joint
bank сохраняет прежнее joint all17-origin-present и max(v22)<cut, а native
personal bank — прежнюю personal маску. Union observed native origins
восстанавливается на fitcut из PRESENT любого имени, а не для issuance.
Запросы дня, где все ABSENT_FINAL, не входят в обучение. Частично наблюдаемый
origin даёт ту же personal/joint маску, что исходный native algorithm.
PENDING к cut не считается ABSENT; если он должен был быть финализирован
для DEV parity, это STOP контракта, а не дополнительное posthoc исключение.
Future Y quality может влиять на прежний training/score eligibility после
receipt; она не влияет на requests или origin-status PRESENT.

## Доказательство неизменности qualified F на прежнем DEV grid

При равенстве pre-origin bar/source receipts прежним допущенным префиксам,
неизменном fitcut расписании и отсутствии request-driven side effects:
1. Индукция по receipts: state перед каждым старым origin тот же, поскольку
   промежуточные civil requests не меняют state; native feature vector тот же.
2. Индукция по fitcut: extra all-absent origins не входят в bank, personal/
   joint native masks и maturity те же; teacher denominators на старых
   origins те же по п.1. Значит нормировки, fit и параметры те же.
3. Source/age query state на старом origin тот же: source receipt обновляется
   один раз; extra queries не обучают nuisance или source state. Следовательно,
   F на старом origin совпадает. Это не доказательство только по одинаковому
   итоговому score — нужен поэлементный issue/teacher/state hash replay.

Перед actual production implementation обязательна DEV54 проверка от raw
2016/2018: прежний request grid vs civil extension, все старые features,
issued predictions, source states, teacher masks/denominator hashes и fitted
параметры. Никаких новых DEV quality metrics для выбора календаря/лагов.
Civil requests вне benchmark — отдельный delivery ledger; benchmark index
остаётся **только evaluation subset**, с исходными h/Y/масками/весами M17.
Нельзя повысить качество удалением старого benchmark origin или заменить
benchmark на все civil days. Pending/STOP на нём — failure, не free deletion.

## Closed-channel scope: только явно lagged known information

Для потенциального composition adapter разрешим выбрать только C_h(u),
с available_from<09:00 d и u<d, сохранив original_target_date v_h(u),
source version, original origin и fit/HP/source clocks. Если actual v_h(u)
ещё не известна, сохранить immutable original h/target rule и pending v;
actual target-date заполняется лишь после receipt как label/provenance
metadata и не передаётся head feature API. Planned target date допустима
в feature только со своим before-issue calendar proof. Не читать target Y
этого closed forecast и не использовать его future error. Не подбирать u
по близости v к realised native target; фиксированное правило — последний
действительно доступный original origin, ties по version contract.

Это known **predictor**, а не прогноз того же Y_h(d). Не переименовывать
v_h(u) в T_h(d), не считать u+lag равным d, не сдвигать оценочные labels.
Current-bar C_h(d) недоступен morning d, даже если файл имеет date=d.
u<d недостаточно: actual source/feature/HP availability всё равно должна
быть доказана; future HP нельзя легализовать одним лагом.

Scope композиции: §7 допускает closed sources как информацию, однако
ненулевой lagged input сам по себе не доказывает выполнение исходного
состава гибрида и quality gates. Если он меняет F training/path/selector,
это новая неквалифицированная процедура, нужен собственный DEV gate.
Если он используется лишь во внешнем заранее зафиксированном bounded head
с uniform certificate, F-path остаётся неизменным, а common closed stream,
mask и те же closed values обязательны для всех controls. Certificate
может не требовать совпадения target, но интерпретация остаётся «head
использует старый known predictor», не contemporaneous closed anchor.
Composition compatibility и numerical clock admission остаются pending;
ни lambda/delta, ни состав P, ни новый learner здесь не выбраны.

## Реализуемый scope следующей инженерной карты

Новые отдельные modules, не sealed scaffolds: civil-origin generator,
receipt-only provider, append-only issue/status ledger, native-eligibility
adapter и metadata-only delivery comparator. Реальный source/learner не
подставлять до production/source card и guards. Всего нужны три доказуемых
input контракта: (a) raw/source version delivery before issue, (b) final
origin-bar status before teacher cut, (c) native feature-clock/parity.
Календарь requests теперь не blocker: он детерминирован. Если любое из
(a–c) невозможно доказать на старом DEV algorithm, exact causal morning
extension этого algorithm невозможна без новой квалификации; нельзя
лечить это переименованием as-ofbar issue или изменением прежних метрик.


Паспорт проверки: `python3 -W error docs/plany/gibrid/source_closed_forward_origin/civil_provider/pure.py`.
Synthetic receipt-state и teacher invariance PASS не являются фактической
DEV parity или историческим доказательством availability; эти проверки
проводятся только по следующей отдельно фиксированной инженерной карте.
