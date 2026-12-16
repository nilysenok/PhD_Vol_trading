# Минимальный own-L_J dev replay: план реализации

17.12.2026. Только source-code план. Новые модули, dev values и итоговые
панели этим документом не выполнялись. Координатор может передать
реализацию architecture параллельно независимой проверке837. Не нужны
новая архитектура, source или подбор параметров.

## Цель и граница

Реализовать прямой S01 → B/XP → T0 → L_J replay тех же 54 dev ключей:
full: 2015Q1…Q4 + 2016, T2019: 2015Q1…2017Q4 + 2018; каждый h1/5/22.
Никаких full2017–2025/test2019 loaders в этой реализации. Название
ветки `T2019` здесь означает dev endpoint2018, не чтение test2019.
Ни одного нового QLIKE/RMSE/MAE: цель — identity прогнозов и причинности.
Нельзя выпускать новый кандидат или переименовать этот replay в цель.

## Минимальные новые файлы и ответственность

1. `models_v2/gl3v/gibrid/own_lj_dev.py`: preflight, два dev endpoints,
   хронологическая очередь, export/parity, CLI с `--check` без перезаписи.
   Import readers только после preflight. Нет общего endpoint аргумента
   и нет `--allow-final`/environment обходов. Документировать ровно два
   выбранных source SHA из существующего dev source audit.
2. `docs/plany/gibrid/own_lj_dev/`: карточка/manifest, forecast exports,
   masks/states/parameter/bank metadata, parity report. Новый release ID,
   не перезаписывать early618/816/819 caches или старые ledger.
3. Независимый checker — отдельный владелец review; другой путь к raw
   источнику/XP и независимая формула issue. Его файлы implementation
   agent не правит. Сначала согласовать экспорт, затем реальный replay.

Первый primary может переиспользовать проверенные **чистые** функции,
сохраняя их точную арифметику. Рефакторить source/feature kernels сейчас
не нужно: иначе parity одновременно проверяет две новые реализации.
Позднее чистый production package выделяется лишь после parity. Нельзя
просто вызвать `screen820.recover` и назвать это собственным raw replay.

## Узкий call graph primary

| Задача | Переиспользовать | Что не вызывать |
|---|---|---|
| Source | `screen591.source('2016-12-31'/'2018-12-31')` после gate | Любой final reader/расширение guards |
| B | `pair591.query(panel,s,names)['B']` | Закрытые прогнозы и H152 |
| XP | `revisions596.trajectory(panel,names,cut)`; `repeat601.features(path,s)[1]` | `option597.read`, RVI-grid, screen616 metrics |
| T0 features | `queue815.history`, `queue816.transform` | Intraday read/describe из транзитивных imports |
| T0 fit/issue | `queue816.eligible`, `queue816.apply` | `screen816.branch`, cache621 как модельный input |
| L_J features | `queue819.build`, прежние `joint`/`codes[:,:,30]` | Caches как источник текущего L_J |
| L_J fit/issue | `queue819.eligible/apply` | `screen819.score/evaluate/decision` |
| Target/quality | `pair591.labels`, `queue746.trainmask` | Current loss/benchmark/H152 |

`queue815` импортирует diagnostic цепочку queue814/813/811, но history
и transform не вызывают её reader. При реализации проверить import
side effects текстом; не утверждать чистоту всего import closure только
по таблице. Допускается отложенный import нужных функций после gate.
Если обнаружен eager read — остановиться и вынести pure функции отдельно
с точным AST/тестом, не открывать reader ради удобства импорта.

## Один проход по блокам

Для каждого tag независимо: reader даёт собственный panel endpoint;
names sorted, ровно17. Query axis — union raw dates >=01.01.2015,
как pivot screen777. Не отбирать universe по наличию будущих Y.
Ветви не делят изменяемые параметры/archives.

Для каждого исходного блока b:

1. Cut/end — его start/end; физический panel только date<=end. Query s
   — исходные union dates внутри b. `trajectory` fit на date<cut,
   replay state от первых22 положительных RV. `repeat601.features`
   выбирает state строго до каждого s; XP имеет shape(len(s),17,3).
2. B через query, T0 history через последние20 личных дат; transform
   даёт z16/ok20. Никакой membership текущего origin в query не нужен.
3. L_J donor features через `queue819.build(panel,names,s,joint)`,
   где joint=history[-1].sum(-1)>=9; ok819=codes[:,:,30]==1.
   B, XP, T0, features/masks нормируются и соединяются по своему h.
4. Для каждого h сначала `queue816.eligible(old816[h],cut)`, потом
   `apply` и immutable T0. Существующий apply вычисляет также O/R и
   другие уровни; их разрешено временно сохранить ради точного matured
   schema/support, без оценки их потерь или нового выбора моделей.
5. Затем `queue819.eligible(old819[h],cut)` и `apply` на **этот текущий
   T0_h**; выбрать L_J, сохранить C_J только если нужен обязательному
   старому сравнительному parity. Остальные forecast arrays не оценивать.
6. Только после issue получить Y/v текущего блока. Для **внутреннего**
   квартала: mask816=trainmask&ok20; old816 append (s,v,i,z16,
   `queue816.matured(Y,mask,XP,issued816)`). mask819=trainmask&ok819;
   old819 append (s,v,i,z19,Y/immutableT0). Проверить s<v<=end;
   следующий eligible дополнительно проверяет v<cut. Внешний год
   в dev replay не пополняет **ни один** training archive.

Первый квартал естественно cold, T0=XP и L_J=T0. Не пытаться сделать
его поддержанным новыми pseudo targets. Учебный XP не зависит от
архивов RVI/feedback618: значение чисто из trajectory/features данного
cut. Поэтому отдельный2014Q4 XP-only блок для parity2015+ не нужен;
история2014 всё равно присутствует в raw pre-cut state fit.

## Что экспортировать до сверки

На key=(tag,block,h) ordered s/names; B/XP/T0/L_J float64, targetY/v,
ready20/joint/codes/ready819; raw z16/z19; active ids/rows/centers/scales;
β и solver gradient; state parameter cut, q/v параметры и начальный
state; bank row manifest (s,v,i,sourceblock,denominator SHA).
Личные target даты не заменять общим календарём. Недопустимые метки
остаются в явной маске, не удаляют forecast row. Teacher y/r export
должен иметь свою maturity/prefix provenance, не только checksum.

Бинарный hash: C-order `<f8`, как исходные streams. Сначала попытаться
bitwise identity при той же арифметике. Если честный порядок вычисления
отличается, сохранить оба SHA и объяснение; numerical CHECK <=1e-11
absolute и relative для каждого float, не только средних. Metadata,
маски, origins/v/h/names должны совпадать точно.

## Parity oracle отделён от модели

Reader primary не вызывает cache621/recover. Независимый **parity layer**
может после raw replay читать уже подписанные dev streams/caches:
B/XP из K621, T0 из K816, L_J из K819. Проверять точные прежние
hash/length/key manifests, не принимать cache потому, что он существует.
Oracle не выбирает параметры и не влияет на forecast values.
Новый reader current values ни в одном месте не берёт из oracle.

Минимальная сводка: 54 ключа; 216 выбранных forecast matrices (B,XP,T0,L_J),
каждое значение, source/h join и все cold/support masks. Число скаляров
получается из подписанного shape manifest, не берётся на веру. Старые
stream команды могут воспроизводить dev ledger только в oracle режиме;
не запускать benchmark/DM или оценочные loss функции вместе с replay.

## Gate готовности к следующему шагу

Сначала pure синтетика и import-side-effect audit. Затем root фиксирует
карточку/код/export контракт; только после этого разрешённый dev replay.
Независимый checker подтверждает source/XP/fit/issue и parity54, физические
prefix для начала/конца каждого блока и synthetic future mutation.
Повтор primary `--check` не пишет файлы и подтверждает source/code hashes.

PASS даёт технически воспроизводимую собственную absolute L_J chain;
он **не** квалифицирует нового NFCI кандидата и не открывает final.
Только затем отдельная production реализация annualJanY по
LJ_PRODUCTION_SCHEDULE.md, с настоящим 6/6 кандидатом, источниковым
расширением и ещё одним запечатанным gate до final readers.
