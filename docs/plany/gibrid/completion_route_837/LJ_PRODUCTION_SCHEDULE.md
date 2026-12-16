# Предложение production schedule для собственного L_J

17.12.2026. Только статическая спецификация до независимой критики и
фиксации. Она не исполняет source-reader, не открывает панели и не
разрешает итоговую оценку. Требуется настоящий квалифицированный
кандидат с 6/6 и отдельная production карточка. Это предложение одного
расписания, а не меню с выбором по будущему качеству.

## Согласование с Г-006

Г-006 §18 разделяет выбор правил, начальное обучение и заранее заданную
последовательную адаптацию. Правила full выбираются только до 31.12.2016;
test2019 имеет обучение 2014–2017 и валидацию 2018. **После фиксации
правил на каждом annual cut 01.01.Y детерминированно присоединяются
созревшие teacher-ответы прошлого, включая validation2016 для full2017
и validation2018 для test2019.** Это явный adaptation шаг, не переименование
validation в initial training и не подбор cadence по итогам.

Первоначальный статический проект предлагал whole-year freezes Jan2016
для 2017 и Jan2018 для 2019. До любого нового outcome/fit он заменён
по [независимой критике](LJ_SCHEDULE_REVIEW.md) и решению координатора
на **одно annual JanY**. `boundary513` подтверждает только special Q1,
а не whole-year freeze; он не основание для прежнего предложения.
Это поправка проектирования до outcomes, а не неуспешная попытка модели.

Closed HAR-J/LightGBM/XGB не импортируются production learner и не
переобучаются. H152 остаётся benchmark, не опора для обучения. L_J —
собственный граф LJ_DEPENDENCY.md. Никакого R22-E или OOS доступа.

## Одно предлагаемое расписание

| Ветка / выпуск | Cut обучения коэффициентов и prior-параметров XP | Raw скрытое состояние | Teacher-ответы |
|---|---|---|---|
| Warm teacher 2014Q4 | Начало квартала | Строго прошлые личные RV | Подготовка XP; T0/L_J history ещё cold |
| Учебные teacher-кварталы | Начало квартала | Предыдущие RV до каждой выдачи | Только прошлые завершённые кварталы |
| Dev full 2016 | 01.01.2016 | Причинно обновляется внутри 2016 | Архив учебных кварталов 2015 |
| Full 2017…2025 | **01.01.Y ежегодно** | Причинно обновляется внутри Y | Неизменные выданные teacher-ответы с v_h<01.01.Y |
| Dev T2019 2018 | 01.01.2018 | Причинно обновляется внутри 2018 | Учебные кварталы 2015…2017 |
| Final test2019 | **01.01.2019** | Причинно обновляется внутри 2019 | Прежний учебный архив и mature validation2018 по явной адаптации |

У всех outer лет одно правило: fit/refit только на annual cut, параметры,
центры/scales и teacher training mask заморожены внутри года. Наблюдения
внешнего года могут стать teacher-историей следующего года только после
собственной выдачи и фактического receipt, через неизменяемую очередь.
Нельзя заменить annual fit квартальным outer fit или выбрать другое
включение validation по full/test2019. Сами квартальные teacher-выдачи
на начальном учебном отрезке сохраняют исходное квартальное расписание.
Extended не входит в эту спецификацию; по умолчанию не выпускается.

## Quarterly teacher bank — не counterfactual hindsight

Учебные кварталы выдают собственные B/XP/T0/L_J до своих Y, как screen616,
screen816, screen819. Сохранить промежуточные O/R и иные величины,
реально нужные общим support-гейтам, вместо их молчаливого упрощения.
Все параметры, basis/centers, support/fallback и source hashes пишутся
при выдаче. Mature Y делится на **сохранённый** XP/T0/L_J того origin/h,
не на модель, заново fitted на более длинном будущем префиксе.

После каждого завершённого календарного квартала выданные строки
переходят в append-only teacher bank только при прежних правилах:
origin и личная target date находятся внутри того же квартала, s<v_h,
Y_h>0, штатное IRAO-исключение, ready mask. Пересекающий границу h22
не доучитывается позднее тайком; он остаётся в forecast/evaluation
объекте, но не в этой teacher bank, как в прежних внутренних блоках.
При чтении на cut обязательно v_h<cut; equality не считается зрелостью.

Годовые validation/outer forecasts при дальнейшем разрешённом пополнении
разделяются на receipt batches по кварталам по тем же условиям. Их
нельзя заменить задним числом воображаемыми квартальными моделями.
На full2017 fit допускаются зрелые immutable teacher значения 2016;
на test2019 fit — зрелые immutable значения 2018. В последующие full
годы это же правило добавляет прошлогодний teacher prefix. Во время outer Y коэффициенты не переоцениваются,
хотя bank может пополняться причинно для следующего годового cut.
Учебные строки не исключаются по знаку ошибки или полезности источника.

## Развести два типа состояния

1. `state592.fit`: q/v/prior variance параметры фиксированы на заданный
   training cut. Начальные 22 положительных RV и IRAO-break прежние.
   `state592.update` принимает предыдущие личные RV до origin даже
   внутри validation/outer; это state filtering, не refit коэффициентов.
   При новом annual parameter cut заново fit q/v по date<cut, затем
   replay состояния от первых 22 наблюдений с этими параметрами до
   origin. Перенос старого конечного state с заменой q/v не эквивалентен
   `revisions596.trajectory` и запрещён. Immutable teacher denominators
   не пересчитываются новым replay; только текущий state принадлежит
   новому parameter cut.
2. T0/L_J β, centers/scales и support вычисляются один раз на начале
   outer года из разрешённой teacher bank. Query использует прошлые
   20/27 RV и собственные текущие B/XP; неизвестность даёт прежний
   XP→T0→L_J fallback. Общие support/diagnostic tests не удаляются.
3. Для дополнительного native Y/L_J кандидата действует его собственная
   квалифицированная карточка. Ни kernel, ни shared регрессия не становятся
   автоматически годовым production learner. До final нужно явно привязать
   его freeze/queue к этой же границе и актуальному собственному basis.
   Нет переноса чужих fitted коэффициентов или смешения cut-basis.

## Source allowlist и preflight до любого reader

Разрешены только код, sealed rule/config, source metadata, raw S01 RV
2014…31.12.2025 для prediction и S02 provenance-аудит в объявленном
scope. Отдельный target/scorer reader может получить RV до 03.02.2026
только для исходных разрешённых final targets; эти будущие значения
никогда не передаются prediction API и не расширяют origin scope.
Прогнозная universe — ровно прежние 17 имён. Личный календарь не сжимается
по quality Y. Raw query есть только до s; текущий день и будущие rv не
должны быть доступны в объекте prediction API. Targets — отдельная
личная сессия s+h, а не общий календарный шаг и не сумма h дней.
Для происхождения каждой final forecast источник SHA/physical-prefix
lock строится отдельно; старый development source_sha не переименовывать.

Preflight использует только manifests/документы и обязан до импорта
модельных readers проверить: branch/worktree, commit карточки и кода,
source admission, квалифицированный 6/6, независимый verdict, отсутствие
старых выходов данного release ID, расписание/cuts, allowlist и target
scope. Старый numeric round guard — дополнительный, не заменяющий этот
semantic gate. Обходные environment flags и снятие development guards
из существующих модулей запрещены. Пишется новый явный production API.

Отдельный конкретный source-блокер: weekly NFCI пока собирается только
за 2014–2019. Для full2020–2025 нужен новый source-only допуск vintages,
не современные ревизии и не перенос последнего 2019 значения без age.
Сбор/подпись расширения должны предшествовать model final source join.
Missing/unknown сохраняет прописанный fallback; NO_COLLECTION не равен
обычной NA. Ни completeness будущего источника, ни его timestamps этим
расписанием не подтверждены.

## Обязательный parity и независимый CHECK

До final source — два независимых replay разрешённых dev:
54 (branch,block,h) ключа, все прежние B/XP/T0/L_J значения, размеры,
float hashes, собственные input/target/state/basis manifests. Selected
forecasts должны совпасть со stream/hash прежних dev; разница порядка
арифметики отдельно объясняется и проверяется <=1e-11 absolute/relative,
без ослабления допусков. Старый хеш не «обновляется» под новый результат.
Все 54 независимые source/h join и s/v/ready masks совпадают.

Синтетика и физические prefixes проверяют: нейтральный исход, missing и
cold, defect window, h1/h5/h22 разные anchors, maturity equality,
квартальную границу, source update/NA/NO_COLLECTION, неизвестный origin,
state-update/refit различие, unchanged past при изменении будущего.
Внутри outer Y подменить будущие labels: текущие β/centers неизменны,
raw filter state меняется только после фактического receipt RV; teacher
очередь принимает label лишь по своему разрешённому receipt. Отдельно
проверить, что maturity v_h=cut не входит в fit, а изменение допустимых
validation labels может менять следующий annual fit по фиксированному
adaptation шагу, но не её уже выданные teacher forecasts.

Production export: unique (procedure,branch,origin,ticker,h), positive
finite forecast, отдельные Y/v audit keys, cold/ready/cap/source flags,
model_cut, state_parameter_cut, receipt_quarter, target_date,
archive_admission_cut, bank SHA/parameter SHA/code commit. Binary forecast hash считает
канонический порядок и little-endian float64; таблицы metadata имеют
свой hash. Независимый CHECK заново вычисляет каждый forecast из
собственных raw prefixes, затем отдельный scorer соединяет правильный
Y_h и считает M17. Loss reader не должен работать до sealed forecasts.

## Граница готовности

Таблица annual JanY и явное включение mature validation после фиксации
правил приняты координатором по статической критике до outcomes.
Реализация очереди, receipt-кварталов и source scope всё ещё требует
независимой проверки. Далее — production карточка, код и parity54dev до
итоговой панели. Настоящих команд production пока нет; придуманное имя
CLI не выдаётся за реализованный путь. Все реальные post-export команды
и ограничения существующих parser перечислены в COMMANDS.md.
