# S5/1734 — контракт routing, reader и orchestration

Статус: архитектурный проект, fresh review обязателен.
Это НЕ разрешение реализации, ссылок, git/CEL/cache-мутаций,
чтения рынка, R или V. Ни одна команда ниже сейчас не выполнена.
Базовый пользовательский долг — диагностика устойчивости открытия39,
не новый отбор. OOSкруг8,39открытий и выбранная пара не меняются.

Основание: S5_1734_ustoj.md с override;
krugi/s5_1734_ustoj_review.md и s5_1734_frozen_review.md.
Pure snapshot03 и три старых wrapper в fix_trace_01 сохраняются.
Post-verifier03 не является новым executor или пропуском.

## 1. Неизменные объекты и две отдельные стадии

Frozen git675b014c58c5843ed1e50a19c22d2a11abac2409.
Engine31SHA:
808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8.
Engine32closureSHA:
d5eafd2bcf7ac9cb94a319ef27eddcce0c550e52ac5c8e21683491cd27afbb88.
Полный fixedpoint35 включает U/PF/tekst вне enginehash.
Base d25323b9e92b479c,nomer1734,opening39,size0.74,K20.
Полные22описания: base+21 из03/descriptors.json,
SHA28d03aa01673a08253df9544cbc26efe3637c27eaf26c4ed54b28b4cb12fca1e.
Порядок21hash — EXPECTED из frozen_contract и прежнего листа.
Родные U.sosedi дают15; fixed6 добавляются без изменения native U.
Размер/доли1/20/правила не выбираются по R, даже при нейтральном соседе.

СтадияR_ONLY: отдельная разрешённая разработка,22callbacks.
СтадияV_DIAGNOSTIC: только после R-proof, независимого PASS,
подписи parent, canonical пропуска и21committedlocks.
R_ONLY не может быть преобразована в V добавлением полей в JSON.
Нормализация IRAO, real2015cut, fullraw/новое утро изC103
не входят сюда. Контракт остаётся frozen legacy RAW.

## 2. Полномочия и будущая схема config

Один неизменяемый config на роль/стадию/run_id, без auto-resume.
Обязательные поля R-config:
- schema,stage=R_ONLY,role=author|independent,unique run_id;
- authority: отдельное решение parent с pinned configSHA;
- canonical_root=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap;
- canonical_branch=gl3-v-diap,git worktree identity,source revision;
- trusted engine/35closure/descriptor/wrapper/goal/library SHA;
- size0.74,K20,22ordered IDs:base,01,…,21;
- permitted_rezhim=razrabotka,tf=M10,end=2021-12-30;
- windows ровно native D.OKNA[R,R1,R2],без ключейV/V25/V26;
- 17tickers ровно D.BUMAGI,без новых бумаг/весов/параметров;
- exact source routes,exclusive output root,cache policy;
- csv/outcome allowlist,selected-input hash serialization;
- V-поля/пути/authority/locks отсутствуют,не допускаются даже с null.

Неизвестный stage/окно/источник/поле полномочий — отказ.
R-only dispatcher не имеет ветви proverka и не вызывает
U.ustoj,VO.otkryt,D.vorota,D.zagruzit,DV.zagruzit.
Попытка end>30.12.2021 или режимаproverka — отказ ДО file-open.
Конфиг/непустая строка/слово APPROVED сами не подпись:
issuer — только parent, отдельное явно привязанное решение,
проверяемый committed approval artifact и известный извне SHA.
Исполнитель не создаёт собственное разрешение задним числом.

Native U._proverit(1734,CEL,D.sha_koda(),V) требует
propuska_ustoj.csv уже первым шагом. Это V-only guard.
В R_ONLY его положительный PASS НЕ требуется и не симулируется:
V-пропуск ради R не создаётся. Parent подтвердил это разделение.
В V-stage неизменный _proverit обязателен до записи замков.

## 3. Изоляция файлов и точная карта маршрутов

Будущий новый R-output, например:
data/run/diap_s5_1734_R_author_01/ (только после review/разрешения).
03 не рабочий каталог. В новом runtime/scripts/diap —35физических
копий точных gitblobs,не symlink и не checkout текущего дерева.
Никакого отдельного.git,worktree/git-index переназначения или ROOTpatch.
D.ROOT и RE.ROOT естественно выводятся из frozen __file__.

Предлагаемые aliases создаёт только следующий одобренный лист:
1. Реальный каталог runtime/moex_discovery/data/final_v6/
   candles_10m/stocks;17file-level symlinks <ticker>.parquet
   на canonical_root/тот_же_относительный_путь.
2. File-level alias IMOEX.parquet по native D.PUTI[imoex].
3. File-level alias key_rate_cbr.parquet по native PUTI[stavka_cbr].
4. File-level aliases stavka_klyuchevaya.csv и dividendy_kontr.csv
   по native PUTI[stavka/dividendy]. Это21inputalias всего.
5. Физическая byte-identical копия celi_chestnyj.csv в native
   runtime/docs/plany/diap,sourceSHA и все12значений зафиксированы.
Никаких H1,msp,каталога foreigncopy целиком или links на scripts.
Canonical file может уже быть ссылкой на shared исходник:
сравниваются конечные resolved files,копии источника не создаются.

В R_ONLY runtime/docs/plany/diap/cel НЕ связывать с canonicalCEL,
не создавать там fake reestr/vorota/propuska/замки.
Выбранное R-description1734 — отдельный selected_base.json,
без V-чисел. Native E для R не требует CEL-журнала.
Это дополнительная физическая граница: native F_ZAMOK пока
не является canonical lock-file и не даёт разрешения настоящему V.

Только в отдельном V-stage после полномочий предлагается
одна directory link runtime/docs/plany/diap/cel→canonicalCEL.
До импорта проверять manifest-карту и physical identities;
после trusted import — реальные D/RE/U/VOконстанты,затем
повторять их проверку перед каждым чтением:
- Path(D.PUTI[M10])/<tk>.parquet resolves exactly canonical file;
- IMOEX,ставка,ЦБ,dividend file resolves exactly approved target;
- D.F_ZAMOK,D.F_VOROTA,D.F_USTOJ,D.F_PERESCH,RE.CEL,
  U.CEL,VO.CEL resolve exactly canonical counterparts;
- p=dict(D.PUTI),не foreignputi; native _nastoyashchie(p,[M10,imoex])
  должен сам вернутьTrue,не быть заменён/застаблен.
ДляR файловая M10директория реальная,а17файлов — aliases;
доказательство identity относится к каждому исходному файлу.

Source-evidence: D.ROOT/RE.ROOT=Path(__file__).resolve().parents[2];
D._tot_zhe_fajl сравнивает resolve; _nastoyashchie сравнивает p
с native PUTI. Native _kommit_git отвергает canonical CELlink как
«файл вне проекта»,потому default ROOT — frozen runtime.
Поэтому default callback не используется; ROOT не переназначается.
Эти выводы требуют purefixture доказательства,не заменяют его.
Сейчас ни aliases,ни копии данных,ни CELlink не создавались.

Fresh subprocess python-I-B: trusted wrapper,сначала git-anchored
35file inventory/SHA/physical paths,затем exact external user-site
и обязательные4origins/versions,затем frozen module path первым.
Ни одного c_*/luchshij_c* из текущего дерева/modulecache.
Полный фактический import audit повторяется до каждого callback.

## 4. Bounded factory: неизменная математика,новый provenance

R reader допускает только end=30.12.2021; все raw price/index reads
фильтруют дату В parquet-read,не после materialization2022+.
Уточнение fresh review: path-only native D.chitat_bary открывает17
файлов внутри функции; одна предварительная проверка не закрывает
repoint между check/open. Production I/O поэтому per-file FD-pinned,
а не этот непрозрачный17-fileloop. Финансовые операторы не меняются.
До contentread: native date/режим guard и identitypolicy PASS;
открыть approved resolved source O_RDONLY|O_NOFOLLOW,взять shared
source lease,сверить fstat(dev,inode,size,mtime_ns) с одобренной
leaseidentity. Ошибка — закрытьFD,не передавать его Arrow/CSVreader.
Arrow читает bounded columns/filter из fileobject ТОГО ЖЕ FD,
не переоткрывает pathname;CSVselector также читает pinnedFD.
Все17prices,index,rate,dividend/goal проходят эту границу отдельно.
Aliasrepoint послеopen не переключает объект чтения: FD держит
проверенныйinode;repoint доopen даёт identitymismatch до contentread.
Лизинг/проверки сохраняются до materialization/post-read fstat;
переоткрытие по имени внутриArrow/CSV запрещено и тестируется.
Наш конвейер rawinputs не пишет;leases координируют projectops.
До/после чтения сверить canonicalidentity/fstat и selected-content
SHA:повторное boundedчтение из того же FD сравнивает только выбранные
данные,не запускает стратегию и не хэширует весьparquet. Изменение
даёт ERROR ДО любого terminalSUCCESS. Namespace/data lease и FD
удерживаются на весь reader-call,а inputhash входит вкаждыйcallback.
Несотрудничающий inplacewriter,меняющий bytes и подделывающий metadata,
вне гарантии;не обещать mandatorylockзащиту. Новый обязательный
FSsnapshot/sudo не требуется:гарантия — pinning реально открытого
объекта,согласованность прочитанных данных и leases нашего проекта.
FD-adapter повторяет только I/O-семантику frozen D.chitat_bary,
D.chitat_imoex/IX.chitat/ставки;synthetic equivalence с их неизменными
path-API обязательна. Не monkeypatch pq/native readers/globalD.
Native _granica_chteniya с естественным _nastoyashchie=True вызывается
до FD-open;в V лишь внутри настоящих D.vorota/committedlocks.
Native _chasy сохраняет будни/начала часов10…18.
Не добавлять новую нижнюю границу,которой не было у native reader:
все прежние доступные past bars остаются прогревом.
Финансовые окна ровно native D.OKNA;конецR включает31.12.2021
по старой формуле окна,но новых price-bars за31.12 не читать.
Порядок/типы/дубликаты/17бумаг проверяются перед сборкой.
Native пропуски индекса/LSRG/PHOR и корпоративные разрывы
не чинятся молча этим листом; фиксируются в provenance/ограничениях.

Dividend selector вне engine не вызывает DV.zagruzit:
оно хэширует весь CSV. Чтение только нужных четырёх столбцов;
для каждой строки сначала godna_korr==1 и last_cum_date<=end,
потом преобразовать ticker=str,dps_v_cenah=float64.
Флаг равен числовой1 по native-семантике,не только строке'1'.
Не использовать dps_rub и не подменять DPS коррекцией IRAO.
Выход DataFrame[ticker,last_cum,dps],sort[ticker,last_cum],reset_index.
Futuredate строки не попадают в emitted table/hash и их DPS
не преобразуется в числовую исследовательскую выборку.
Даты/пропуски/дубликаты/значения проверять по native семантике,
не вводить незаявленные отборы выплат или новые суммы.
Native DV не дедуплицирует выплаты: сохранить строки и их порядок
после той же сортировки;не вводить нового dedup или общегоDPScap.
Таблица обязательна: None/defaultemptydivs запрещены.
Пустой разрешённый срез возможен лишь как фактический факт
схемы/дат,не как fallback при ошибке чтения/отсутствии файла.
DV.dobavit_stolbcy остаётся родным: div/g,запрет входа,
предел0<dps/prevclose<0.5 и налог0.87 не меняются.

Основная ставка воспроизводит native D.stavka(razrabotka,osnovnoj):
ЦБ до17.12.2017 включительно,эффективные CSVшаги с18.12.2017;
datefilter до float преобразования,без futurestep/backfill.
Ни msp,ни dissertation/V-rate в R-only factory нет.
Хэшировать только emitted bounded steps/дневной ряд,не полный CSV/
parquet. Native ставка должна покрывать начало/конец без нового
заполнения назад. Индекс обязателен и дневной,и intraday.
FD-adapter собирает те же шаги и вызывает native _v_kalendar;
никаких дополнительных pathopens D.stavka после FD-проверки.

Сборка: D.sobrat_rynok(bars,indexdays,rate,M10,razrabotka,end,
hashi=selected_hashes,dividendy=selected_dividends,indeks=indexbars).
Никаких None,index fallback,кэша D.zagruzit или whole-file inputSHA.
Hash включает schema/dtypes/index/order/values bounded таблиц,
goals,code/library/config/routes. Алгоритм сериализации фиксировать
до R и одинаково применять в двух реализациях; selected-only ключ
будет отличаться от старого whole-file klyuch_vhodov — не подделывать
старый ключ и не объявлять их равными из-за совпадения метрик.
Уровни/ATR/VWAP/отборы native,RAW и inherited warmup неизменны.

## 5. R-only orchestration и доказательства22callbacks

До первого рынка: source/routes/cache/config/authority PASS,
праваR_ONLY,immutable descriptor set,exclusive run folder,
ожидание22IDs; вне этих IDs callback невозможен.
Один bounded R-market на run;baseline затем01…21.
Один top-level evaluate_one на описание — отдельный durable attempt_id:
START с fsync ДО callback,затем SUCCESS/ERROR/INTERRUPTED.
У baseline расчёт метрик И проверка R-equivalence выполняются
ВНУТРИ evaluate ДО единственного terminal outcome. Несходство:
ровно ERROR с subtype=EQUIVALENCE,никогда SUCCESS→ERROR.
Остальные21NOT_RUN не дают START/CSV и не считаются попытками.
Одна стандартная CSVстрока на actualcall,а не две за START+SUCCESS.
22healthy authorcalls и22independentcalls учитываются раздельно:
diagnostic fixed replay,no new hypotheses;прежний N не обнулять.
Внутренние20component расчётов видны,но не20новых настроек.

Native E.poschitat не возвращает childpositions. Для получения trace
без скрытого второго R-прогона evaluate_one должен компоновать
те же операторы: native CP.schitat(market,op,collector),гдеcollector
один раз вызывает native E._odin и сохраняет неизменённые копии
childtuple;затем native E._plecho/I.v_dni и прежняя сборка/sortresult.
Не monkeypatch CP/E/globalcache,не менять tuple по пути вCP.
Это22top-level evaluations,440главныхchildpaths;внутренние
штатные paperpaths отбора также отражаются в provenance.
Никакого отдельного исторического E.poschitat плюс повтор20children.
До R adapter обязан совпасть с НЕИЗМЕННЫМ E.poschitat на
syntheticfixtures по полному schema/result/позициям/комиссии.
Сами wall-clock durations не равны по определению;их schema
сохраняется,все финансовые поля и служебные счётчики сравниваются.
Этот collector не новый денежный режим;independent book обязателен.

Новая future R-ledger allowlist:
docs/plany/diap/cel/prosmotry_s5_1734_frozen_R_S5.csv
(создание/append только после отдельного executionleaf разрешения).
R-mode не имеет write-доступа по policy к старым reestr/vorota/
propuska/ustoj_prosmotry/замкам. Никакой publication через CELlink.
Если parent предпочитает публикацию позже,immutable attemptlog
публикуется им без нового financial callback;повторный учёт запрещён.

Baseline сравнить с разрешёнными полями строки1734:
R/R1/R2 по native POKAZ9 и R_mera до native1e-6;
шесть метрик отдельно,годовые срезы полного portfolio row.
При несходстве baseline — ERROR-equivalence,остальные NOT_RUN,
остановить этот leaf до причины,не исправлять реестр/код/данные.
При отдельной ошибке соседа сохранить error и остальные fixedIDs;
итог не PASS до устранения причины отдельным разрешённым повтором.
Не исключать нейтральные/плохие соседние числа,не фильтровать по R.

Сохранить sum-position и20childpositions,EXECUTED transitions/
выходы/причины из poz/sdelki,а НЕ все исходные rawsignals:
native E._odin возвращает только (poz,sdelki,tablica).
В schema: raw_potential_sob=null и
raw_sob_status=unavailable_public_API;не нули и не выдуманные Sob.
Executed transitions не являются rawpotentialevents.
weighted childtrades для W5,aggregate netting/fee/div/daybook,
full/year/R1/R2 метрики,входные/выходные SHA и правые marks.
Native комиссия0.0005*abs(delta SUMposition),не сумма childfee;
child journal с долями0.74/20,rebate сверяется явно с nativebook.
Independent считает денежную книгу/отбор/relative signal/рост-выход
самостоятельно из входов,а не копированием authorpoz/metrics.
Сверка побарно/подневно,20компонент,агрегат,6метрик/годы/W5/мера;
допуск1e-12 для книги/поз при одинаковойарифметике,отдельно1e-6
для округлённой исторической строки. Любаяневязка расследуется.

IRAO trace — часть тех же22Rcalls,не новая точка/пересчёт:
- последние фактические2014 и первые2015timestamps/OHLC;
- sum и все20childpositions на обоих барах,carry series/entry/exit;
- native gap contribution=prevpoz*log(open/prevclose),fee/div отдельно;
- какие10component используют ostalnye16 и где IRAO входит вindex;
- causal trace rmIRAO→index остальных→x/Pivot/events других16;
- фактический знаменатель nanmean по имеющимбар другимбумагам,
  не искусственное деление всегда16 или новаяимпутация пропусков;
- inherited relativeindex/позиции даже при отсутствии directIRAOcarry.
Нельзя выводить чистоту1734 из отсутствияcarryу контроля1401.
R-equality доказывает legacy RAW regression,не экономическую чистоту
и неV-equivalence. Если rawgap поражаетbaseline,ограничение явно
попадает в R-proof/вердикт ДО возможного V-решения parent.
Не вычитать log100 и не переносить C103units/realstart незаметно.
Для internalfeatures/events нужен отдельный deterministic feature_trace
из того же boundedmarket,а не выдуманные rawsignals из childtuple.
Pure c_ryad_signala.ryady/urovni_ryada/sobytiya дают relativeindex,
x/уровни и НЕФИЛЬТРОВАННЫЕ relativeevents;так их и маркировать.
Эти частичные purefeatures — отдельный namespace,не замена
недоступного raw_potential_sob полной стратегии.
Ни E._odin/E.poschitat/CP.schitat,ни финансовый путь повторно не
вызываются. Процедура заранее задана на feature-settings fixed22,
не добавляет стратегию/прибыль/Sharpe;еёsourceSHA,inputSHA,settings,
вызовы/артефакты явно вprovenance. Independent повторяет её отдельно.

## 6. Numba cache: отдельный контракт ДО import

До любого numba/c_* import задать штатный NUMBA_CACHE_DIR
на новый nonsymlink каталог OUT/cache/numba,вне frozen inventory.
Каталог изначально пустой,не копировать user/старые R/03cache.
python-I-B блокирует pyc-запись; NUMBA_CACHE_DIR задаётся process env,
не monkeypatch numba.config/decorators и не отключать JIT.
До import launcher проверяет ВСЕ унаследованные NUMBA_*.
Разрешены только NUMBA_CACHE_DIR=exactphasepath и
NUMBA_DISABLE_JIT=0;отсутствующие два ключа явно задаются.
Любой неизвестный/другой inherited NUMBA_* — отказ,не silentunset.
CPU_NAME/CPU_FEATURES/OPT/FAST_MATH/NUM_THREADS overrides запрещены.
Новый cwd не содержит .numba_config.yaml;configfile/fallback запрещён.
После import ДО compile сверить effective config и native dispatcher
targetoptions с закреплёнными версиями/defaults: JIT enabled,
CPU/features/optimization/error_model/parallel/fastmath не изменены.
Host CPU/llvmlite/defaultoptions фиксируются в manifest и должны
совпасть cold/warm и R/independent;не подбирать «совместимый» target.
Source35 не менять; никакие nbi/nbc/pyc в scripts/diap не разрешать.
Пустой реальный source __pycache__ — только известный importeffect.

До R независимые synthetic cold/warm процессы должны показать:
1. njit-функции того же native кода реально компилируются/кэшируются;
2. cachefiles только в explicit freshcache,source35SHA прежние;
3. cold/warm позиции,выходы,fee/div/daybook совпадают;
4. warm читает только cache той же syntheticfixture/source/library/CPU;
5. wrong path/link/неразрешённый nonemptycache/old usercache/чужой nbc
   вызывают отказ,а не fallback или отключение JIT.
Это synthetic proof,не скрытый двойной R-run.
Фазы cold и оба R начинают только с пустого freshcache.
Единственное nonemptyinitial исключение — SYNTHETIC_WARM:
принимает РОВНО hashed output предзаданного cold того же fixture/
source/libs/CPU,без лишних/изменённыхфайлов. Это отдельныйphaseconfig.
AuthorR и independentR каждый начинают со своего freshcache;
не греть/повторять финансовые22callbacks ради warmproof.
В manifest: фактические numba.config.CACHE_DIR,NUMBA env,
Python/NumPy/Numba/llvmlite/CPU/OS,cache file inventory/SHA,
initial-empty evidence и syntheticcold/warmproofSHA.
Кэш не авторитет денег: совпадение проверяет независимый book.

## 7. Поздний V-stage: guard,commitcallback,canonical identity

Это только future контракт,не полномочие текущего R-config.
До V parent должен отдельно одобрить immutable R-proof и
independent verdict,включая RAW/IRAOограничение;подписать exact
21descriptors/engine/runtime/wrapper/inputSHA/routes/cacheplan.
Настоящий canonical propuska_ustoj.csv(v,data,nomer,razreshil)
пишет только parent;одна эта строка не заменяет bound approval.
Canonical metadatapreflight читает только нужные identityfields,
не использует старыеVметрики для выбора21. НовогоRbaselineVrecalc нет.

После отдельно одобренного CELlink/identityproof:
1. Native U._proverit(1734,CEL,D.sha_koda(),V),без изменений.
   SHA совпадает естественно808f;никакого peresch/compatibility bypass.
2. Ровно native15 равны frozen первым15;добавить fixed6 изmanifest.
   Проверить exact21orderedops и отсутствие всех21вlocks/results.
3. Повторно проверить source/inputs/approval/CSVprefix/identity,
   затем записать ровно21canonicallockrow с nomer1734/hash,
   durable fsync и неизменным старым prefix;ничего не удалять.
4. Вызвать НОВЫЙ настоящий kommit(files,message)->(ok,evidence).
5. Только при подтверждённом21lockcommit открыть21native D.vorota
   contexts через ExitStack с canonical F_ZAMOK и F_USTOJ.
6. Единожды bounded Vfactory до03.02.2026 внутриcontexts,
   затем21fixedcallbacks того же collector;ни базового нового открытия,
   ни новой пары или повторного набораchildрасчётов радиtrace.
Native U.ustoj не вызывать: оно hardcodes15+D.zagruzit.
Нужен новый auditedorchestrator после неизменного _proverit.
D.vorota не имеет commitcallback;его нельзя выдавать за коммиттер.

Exact callback allowlist на этапеlocks — только resolved
canonicalCEL/vorota_zamok.csv. Корень/ветка/worktree/gitdir проверяются
по canonicalroot,не по frozen RE.ROOT. Никакого isolatedgitmirror.
Под короткой root-coordinated git/journal transaction:
- проверить HEAD/expectedparent,старыйprefix и21exactappenddiff;
- git-C canonicalroot add -- exact_relative_lockpath;
- git-C canonicalroot commit -m <message> -- exact_relative_lockpath;
- без --no-verify;hooks и реальныеошибки видимы;
- diff-tree commit содержит только allowlisted lockpath;
- gitshow committedblobSHA==fsyncedworktreeSHA,все21rowsнаместе;
- commit достижим из текущегоcanonicalHEAD,файл/resolvedidentity
  не менялись;проверить ещё раз ДО rawVfile-open.
Чужие stagedfiles/ветки/копии не захватывать. Callback returnsTrue
только после этих проверок;не делать fake-success/скрытый retry.

РезультатыV имеют другой будущий allowlist: append21rows в
canonical ustoj_prosmotry.csv плюс exact signed artifactpaths,
не reestr.csv/vorota.csv. Он требует отдельного review передV.
21views входят в поправку S5,не21новое открытие;внутренниеRметрики
того же Vcallback не считаются вторым callback,но сам повтор виден.

## 8. Сбои,повторы и immutable evidence

Exclusive OUT,никакого overwrite;run manifest и START до счёта.
Outcome/ошибка/traceback/partial artifacts пишутся сразу с fsync.
Input/cache/bootstrap failure ДО callback:0financialcalls,не fake22.
Financialfailure: actual START считается,NOT_RUN не попытка.
Любой corrected rerun — новыйrun_id/OUT/attempt,старое сохраняется.
Saved-only verifier не вызывает рынок/стратегии и не меняетCSV N.

Отказ guard:ни lockcommit,ни V-read. Ошибка при записи21locks,
hook/commit failure,таймаут/прерывание после commit либо rollback:
состояние BLOCKED_NO_V;сохранить locks/evidence,ничего не удалять,
не reset/restore/stash чужого,не начинать новый guard как fresh.
Повторный native _proverit сам отвергнет уже начатые locks.
Рассмотрение recovery — отдельный read-only inspection и решение
parent/новый audited leaf;не автоматическое «снятьзамки иповторить».
Наличие поздно обнаруженногоcommit не превращает ERROR вразрешение.
Перед каждым V-reader вновь verify committedlockSHA/ancestry/identity;
rollback/подмена CSV/contextglobals немедленно отказывают до чтения.

R-output на22IDs: config/authority/source/routes/bootstrap/cachemanifest,
selected inputs+SHA,scheduler START/outcomes,base/01…21 artifacts,
20childpositions/trades и aggregatebook,IRAOtrace,R-proof/report.
Все новые outputs только в данном OUT;publish копия/учёт по allowlist.
Library/input/code/output/cache SHA и timestampsUTC сохраняются;
бары интерпретируются в прежнем московском времени,не сдвигаются.
Независимый OUT свежий,не строит ответ из authorpositions.
Архив snapshot03/post-verifier/sourcefixtrace остаётся отдельным.

## 9. Required pure/synthetic matrix до дальнейшей реализации/R

Отдельный checker пишет тесты;автор исполнения их не меняет.
Нужны положительные fixtures и реальные mutationcases:
- trustedgit31/32/35,полный fixedpoint,pre-import forgedsnapshot/body;
- fake site-packages,missing4/changedorigin/version,pthнеисполнение;
- file-level alias identity,wrongtarget/linksources/repoint duringread;
- native _nastoyashchie=True на defaultp,canonicalF_ZAMOKidentity
  только после Vroute;RruntimeCELотсутствует,несимулированныйguard;
- R-config cVkey/end2022/proverka/Vpermission/wrongstage -> deny
  доopen;нулевыевызовыD.vorota/U.ustoj/zagruzit/DV.zagruzit;
- queryfilters/upperbound+1day,нет read-all-then-slice/fullpriceSHA;
- repoint доFDverification отказ;repoint послеopen не переключает
  FDobject;inplace/selected-hash change ->ERROR до terminalSUCCESS;
- dividend godna/date/ticker/dps mapping,futureDPSdiscard,обязательная
  non-Noneтаблица,положительный пример выплаты/запрета/налога;
- bothindex inputs и coverage rate/effective dates,missingfileотказ;
- native sobrat_rynok иselectedhashbook эквивалентны synthetic
  прежнимinputs;17names/windows/frame/schema/order фиксированы;
- baseline+21exactops,size/K,wronghash/количество/перестановкаdeny;
-22author/22independentSTART,outcomes/errors,нет doubleCSVcount;
- baselineequivalencefail даёт одинERROR,не SUCCESS→ERROR;
  остальные21NOT_RUN не создают attempt/CSV;
- independent weightedchild/netting/fee/divbook иvyhod_rost,
  rawIRAOcarry+indirectostalnye16fixture,causal futurecorruption;
- raw_sob_status=unavailable_public_API/null сохраняется;executed
  transitions иpureSRfeatures не выдаются за полныйrawSob;
- single-passcollector полностью равен native E.poschitat на
  syntheticfixtures,не меняет childtuple и не пересчитываетихтайно;
- cold/warmNumba policy израздела6,без финансового повторения;
- inheritedunknown/changedNUMBAflags иconfigfile отказываются
  ДОimport;effectiveCPU/options mismatch доcompile;warm принимает
  только точный hashedcoldoutput,аcold/R только emptyfreshcache;
- настоящий unmodified _proverit отказывает без canonicalpropusk,
  wrongSHA/startedlocks;положительный syntheticmetadata guard;
- fakeapproval/changedproof/changedroot/branch/path/extraappenddeny;
- callbackmock failure/timeout/hookreject/commitwrongblob/rollback:
  ниVfile-open,ниfakeTrue,ниdeletion,partiallocksсохранены;
-21locks commit до ExitStack/reader,TOCTOU на каждойгранице;
- R-only иVresultwriteallowlists не могут писатьстарыеvariantjournals;
- immutableoutputs,sourcecachecontamination,wrongrightmarkdeny.

После fresh architecture PASS нужен отдельный кодовый лист
с владением/гейтами,затем independent synthetic PASS и личный
повтор parent;лишь потом отдельное разрешение на R22.
Этот документ не создаёт ссылки/cache,не реализует callback/
подпись/reader/orchestrator и не открывает R/V.
