# Независимые тесты45 — текстовый план до коммита карточки

Обновление после публикации: карточка закоммичена root в
8b6e6f3822bce690e509941e41fad6c7e6318af7. Девять собственных Python-файлов
написаны; oracle и fixtures зафиксированы первыми. Ни producer source45,
ни его численные результаты при составлении ожиданий не читались.
Ниже сохранён первоначальный план; текущий статус — code-only, runtime0.

Статус: подготовка текста, runtime0. Ни Python-кода45, ни producer source,
ни import/collection/pytest/финансовых данных здесь пока нет. Root сначала
сообщает commit опубликованных CARD45/GATES45/L78; только затем разрешается
начать собственный oracle и тестовый код. Исполнение требует отдельного GO.

Прочитаны CARD45_READY.md SHA8764284c… иIMPLEMENTATION_OWNERSHIP.md
SHA03afe151…. Научные правила перепроверить с опубликованной карточкой,
её commit/SHA зафиксировать до первой строки Python. Метаданные публикации
не угадывать. Producer45 будет отдельной ролью; тестировщик production не пишет.

## Владение, только /tmp/trend45_tests

После commit планируются: adapter45.py, fixtures45.py, oracle45.py,
test_trend_cel45_grid_select.py, test_trend_cel45_features.py,
test_trend_cel45_phase_shadow.py, test_trend_cel45_units_execution.py,
test_trend_cel45_storage.py, test_trend_cel45_integration.py.
Каждый файл≤500. Oracle и известные ответы — ДО чтения producer source45;
после фиксации oracle согласовать публичные API и писать только адаптеры.
ROOT/старые tests/source44/unit44/S37/C02 не редактировать. Ни B/C/D моделей,
ни нового gate124, ни реальных price loaders, ни heldout.

Adapter default после переноса — canonical ROOT из расположения tests,
SOURCE=ROOT/scripts/trend. TMP source только явный opt-in, без BASE fallback
и смешивания уже загруженных модулей. Никаких default зависимостей от /tmp.
Fixtures — исключительно сгенерированные own OHLC/календари/cashbook/rates;
fake execution receipts не считать научными full17 попытками.

## Независимые известные ответы

Grid: собственные24 имени по формуле карточки,12dv затем12raw, три2×2 графа
degree2. A W42/84×Q50/75; B fixedtail63q75, p50/60×N2/4 приWPA504;
C fixedtail63q75, overlap10/20×Q50/75. Никаких252/756/резервных параметров.
Raw не участвует в выборе; старые names/graphs/controls не изменяются.

Tail oracle суммирует scalar loss и сортирует окно независимо от producer.
Одинаковая сумма потерь: три одинаковых loss дают J1; двенадцать равных
loss дают J.25. Пустая сумма J0. Шесть равных loss дают J.5, четыре J.75.
Нужны W+1 полностью завершённых own close, без dividend в loss, без trim.
Сверка числового feature имеет точность, но торговые пороги не смягчаются:
равенство отдельно проверяется чистым phase fixture с ровноQ значением.

Overlap oracle рассматривает каждую пару диапазонов отдельно. Identical
range даёт1; disjoint/touch-only даёт0; [100,103]/[101,104] даёт.5;
[100,107]/[101,108] даёт.75; identical flat даёт1. Чередование диапазонов
создаёт полное окно с известным средним. Close можно держать постоянным
внутри обоих диапазонов: tail0, геометрия проверяется независимо от loss.
Каждый cross-day H/L pair валиден; один invalidpair делает окноUNKNOWN,
не уменьшает denominator и не превращается в0.

Phase oracle идёт scalar по ORIGINAL b/m. Все A/B/C определяют k строго
до дня ORIGINAL старта. C запоминает оба решения на одном событии и k.
Поздний seat/month/unitcut не создаёт новый старт. Внутри непрерывного b1
последующее улучшение признака не разрешает вход; после настоящего b0
новый старт переоценивается. При b0 q0, m неизменен.

B: все четыре p/N имеют один ORIGINAL signal, tail states иshadow descriptor
C02 N3/p50 без feature. Проверить имя ивсе поля descriptor, не только числа.
Первый бар/mask/upvalues S37 прежние,504 truncated/min20. p60 false при
wp=.55 не удаляет правильные LEVEL изpercentile; меняется лишь monthly ok.
N2/4 должен менять реальные ticker-days. S50=min(1/k,.5), затем frozen mf;
остаток после mf не перераспределять. Сумма весов≤1, без микроякорей.

Unit44.1: LEVEL invalid доpct; USED WPA invalid лишьANDok. Economicfalse/
min20 undefined не data-invalid. Masked-out badpair не блокирует WPA,
правильные pre/post outcomes разрешены без нового504warmup. Common phase
era latch до ORIGINAL b0; actual cash проверяет effective s*cm,p/pp/xc ДОM.
При held cross-unit leg — STOP, не потеря overnight return и не fakeG0.
Removed finance UNKNOWN отдельно от structural counts, неNone→0.

## Метрика, отбор и сохранение

Собственные mean17/active известные ответы с inactive0, oldfloor
51.882352941176464, C02 comparison отдельно. Candidate между oldfloor и
C02comparison не отклоняется по новому floor. Full/каждая половина Sharpe
≥.92, calendarret≥14.8 ипрежний admitted/next. NaN/inf не проходят.
K по двум соседям; У6<.005 с higherSharpe/complexity/num, затем исторический
development overlap/corr .99/.99, резерв или none, максимум1dv/family.

Append24 atomic: prefix exact, malformed lastrow/repeat/stale snapshot
не оставляют partial write. Ledger45 допускает только новые45names ине
подменяет validator44. started до full17 producer, completed/blocked после,
whole-run STOP на unpriceablepoint. Только distinct started unionregistry;
controls/smoke/audit отдельны, неначатые оставшиеся не executed.
Input manifest включает effective idx/own/cal/flags/rates/cashbook,
typed NaT optionalmetadata отличать от invalid requiredclocks; real guards
до и после producer, без перехвата ради искусственного GREEN.

## Мутации и интеграция

Обязательные semantic mutants: top3→top2 потери, W−1/fullcurrentday,
изменение dividend feature, trim badpair; point-dependent shadowN/p;
economicfalse какpct-mask; re-anchor из filtered/held state; отсутствие
unit AND b; cashguard послеM; лишнее cash redistribution; active-onlywr;
raw chosen; softened half/floor; partialappend; unrecorded attempt.
Тест должен падать на неправильном поведении, не на ImportError.

Fullcopy/native V→SV→IT3→IT/IT2→CEL.check — только после настоящих
integrated development rows45. Новые gate OHLC синтетические; native
has_dev/guards/assertions не подменять, namespace не переключать. Сразу
заявлять fixture precondition, не выдавать early deferred за PASS. Новые
genuine gates запрещены; ROOT hashes/data неизменны. Старый RF curve
отдельно честно описать, не называть его синтетическим OHLC.

До runtime: отдельные source/test SHA freeze, source-only peer иroot GO.
Не более двух CPU вместе с parent full44; запусков на этой стадии нет.
