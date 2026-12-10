# S5/1734 R_ONLY codeleaf677dd3abe: author

Только новая реализация и синтетика. Реальные R22/V,sourcealiases,
CELlinks/пропуска/замки/git-мутации запрещены этим поручением.
Синтетические файлы/cache только tmp или
data/run/diap_s5_1734_r_only_synthetic_01. Pure03/trace01 неизменны.

## API для checker (фиксируется до реализации)

- r_runtime.prepare_source(root)->snapshot: только35gitblobs,
  nativeROOT не меняется;fresh empty root,никаких inputlinks.
- r_runtime.configure_numba(cache,phase,cold_manifest=None,
  environ=None)->bootstrap: phases COLD/R_ONLY/SYNTHETIC_WARM;
  explicit allowlist/effectiveoptions;returns childenv+proof.
- r_runtime.bootstrap(runtime,snapshot,packages,cache_config)->native:
  fresh subprocess,stdlib preflight35/git/physical/package/env,
  затем frozen D/E/I/P/V/CP/SR;SimpleNamespace,никаких globalpatch.
- r_io.read_consistent(route,decoder)->(selected,evidence):
  route={alias,target,identity:{dev,ino,size,mtime_ns}};
  decoder(binary_fileobject),двойной boundeddecode одного FD,
  sharedlease,pre/postidentity+selectedSHA,no pathname reopen.
- r_io.read_prices(route,ticker,end,native),read_index(route,end,native),
  read_dividends(route,end),read_rate(cbr_route,steps_route,end,native):
  ->(selected,evidence);end строгоR,filters внутриArrow,CSVдоDPSfloat.
- r_io.load_market(config,native)->(market,inputproof):17routes,
  explicitdiv/index/rate,native sobrat_rynok;никакого defaultNone.
- r_collector.collect(market,description,native)->result:
  singleCP.schitat+collectorE._odin;позиции,20childpaths,transitions,
  weightedtrades,dni,raw_potential_sob=None/unavailable_public_API.
- r_collector.feature_trace(market,descriptors,native)->puretrace:
  nativeSRfeatures отдельно отfullSob,без E._odin/денежного rerun.
- r_artifacts.evaluate(name,callback,metric_fn,out,ledger,run_id,
  baseline_check=None)->record: durableSTART/одинterminal;
  baseline_check(values) внутри доSUCCESS;errorrecord сохраняется.
- r_only.validate_config(config)->config: strictschema,R_ONLY,
  windows/tickers/22ID/sourceSHA,никакихVkeys/путей/режимов.
- r_only.authorize(config,approval,expected_sha,approval_commit):
  expected_sha/commit извнеconfig,exactparentRpermission,
  committedrecord+config/codeSHA;не создаётapproval ине имеетVstage.
- r_only.run_schedule(config,market,native,out,ledger,baseline):
  base+21healthycallbacks;baselinefailure→21NOT_RUN,неattempts.
- r_only --verify-artifacts OUT: saved-only,nofinancialcallback.
  Production --run требует отдельной parentauthority;сейчас не запускать.

## G1 — Stdlib boundary/config/authority
CHECK: отдельные puretests checker; author source/API review.
EXPECT: unknown/V/config changes denyдоFD/import,35unchanged,
parentauthority не self-issued и не создаётся executor.
EVIDENCE: PASS, финальная независимая synthetic matrix 82/82;
строгие config/request/authority и imports boundaries проверены.

## Текущий checkpoint реализации (ещё НЕ готово к R)

Пять разрешённых модулей написаны. Stdlib fresh-I-B import
всех5 без numpy/pandas/pyarrow/numba/c_* — PASS;compile/AST
на последней проверке: only278/35,runtime195/31,io226/42,
collector161/49,artifacts225/32 (строки/максимум функции).
Последующие размерные проверки повторить после финальных правок.

Авторский первый полный synthetic:65PASS/1устаревшаяpositivefixture
(неполныйsavedresult schema);checker дополнил fixture. Его следующие
точечные negatives выявили omittedhash/Nonefallback/cachefileedge:
исправлены exact artifact inventory и bindings,обязательные типы
div/index/rate иrealcache directory,без изменения тестов автором.
Также исправлены -I versionmetadata через явныйexternalmetadata path
и канонический int(OPT)=3,не compilerpatch.

Текущий checker fullgenuine synthetic прогон: все22descriptor,
native E противsingleCPcollector и own20childbook/W5/IRAO;
после него compiled syntheticwarm. Sourceзаморожен до его результата.
Не менялись реальныеdatasets,aliases,CEL,permissions/locks/.git;
реальных R22/V иmarketFD не было.

Остался self-review fix после текущего suite: permanent
launch/worker phasefailure evidence(traceback,0callbacks доSTART),
но только в свежем output созданном послеauthority;не трогать
existingout/неуспешныйauthority/request. Также добавить явный
native.RE.ROOT anchor рядом сnative.D.ROOT. Затем sourcefreeze,
полный авторский повторchecker suite и parentперепроверка.
Production authorCLI должен role=author;own22 отдельнымrunner.
Worker cache exactsavedconfig/request/authority/path/phase/context
crossbindings уже реализованы до bootstrap.

Checkpoint update: checker полный76synthetic PASS532.32s,
все22nativeE/collector/ownbook+W5/years/IRAO,cold/warmcache.
После этого permanent phase_failure/одноразовыйclaim/RE.ROOT
пакет реализован;source5 снова заморожен. Текущий full82 идёт.
В permanentfailures естьtraceback/actualSTARTcount,нетfakeSTART;
existingout/authorityfail/requestfail остаются вне ownedwrite scope.
Один найденныйдополнительныйmarker launch_failure.json пока
ожидает конца82freeze: добавить вclaimdenylist,проверить targeted
claim/phase matrix;предыдущие финансовыеоператоры не меняются.

## G2 — FD/predicate/полный ETL
CHECK: checker syntheticFD/parquet/CSV fixtures.
EXPECT: repoint/inplace/content changes fail beforeterminal;
native-price/index/div/rate equivalence,никаких future rows/fullSHA.
EVIDENCE: PASS, финальная matrix 82/82, bounded FD/ETL,
изменения identity/selected content и no-None negatives.

## G3 — Single-pass portfolio/money/observability
CHECK: checker independentmoneyoracle и nativeE equivalence.
EXPECT:20childpaths,size0.74,K20,netting/book/trades равны;
executedtransitions не выданы за rawSob;puretrace отдельно.
EVIDENCE: PASS, все 22 fixed descriptions: untouched native E,
single CP collector и independent 20 child paths совпали.
Own book/metrics/years/W5/IRAO matched, netting ненулевой.

## G4 — Durable scheduler22/baseline/outcomes
CHECK: checker synthetic scheduler/error/artifact tests.
EXPECT:22healthycallbacks,440childpaths;baselinefail одинERROR,
21NOT_RUN,каждыйactualcallоднаCSVстрока,immutableout.
EVIDENCE: PASS, scheduler/baseline/outcomes/artifact и lifecycle
negatives в финальной 82/82; автор targeted 14/14 после marker.

## G5 — Cache cold/warm и source/environment isolation
CHECK: checker freshsubprocess syntheticcold/warm tests.
EXPECT:effectiveNUMBAallowlist доcompile,freshRcache,
warmтолькоexactsyntheticcold,никакихsourcecachefiles/oldcache/JITfallback.
EVIDENCE: PASS, genuine fresh cold и SYNTHETIC_WARM одной
actual fixture; 17 cache entries и их SHA совпали точно.
Проверены effective env, source inventory и естественные ROOT.

## G6 — Полный independent syntheticPASS и лимиты
CHECK: полная matrixchecker + compile/AST<=500/60.
EXPECT:PASSбезослаблениятестов;parentличноповторяетпередследующимGO.
EVIDENCE: checker 82 PASS in 240.18s, exit 0. Авторский targeted
14 PASS и AST limits PASS; parent full CHECK ещё отдельный gate.

## G7 — Исторический запуск не был разрешён
CHECK: ручной scope review поручения parent и артефактов этого листа.
EXPECT:0marketFD/0realR/V/nativeVguard/links/git/CELpermissions.
EVIDENCE: 0 real market FD/R/V/native V guards/aliases/CEL/locks;
автор выполнял только pure/fixture проверки. R execution NO-GO.

## Финальный checkpoint: lifecycle и будущий R-only учёт

Checker full82: 81 PASS, один недостаток синтетического сценария:
netting равен нулю при плотной сетке. Все 22 численных сравнения,
денежная книга, W5, годы, IRAO и lifecycle-проверки прошли.
Checker добавляет пропуски позднего слота/следующего утра только
в synthetic fixture; фиксированные 22 описания не меняются.

После окончания freeze добавлен ровно один marker:
claim_worker отвергает launch_failure.json до imports/FD.
Повторный --worker не может продолжить ранее неудачный launch.
Пять source-модулей снова заморожены для checker.
Авторские тесты не изменялись. Финальный PASS ещё ожидается.

Будущий разрешённый R-only учёт разделяется по ролям:
author — cel/prosmotry_s5_1734_frozen_R_S5.csv;
independent — cel/prosmotry_s5_1734_frozen_R_independent_S5.csv.
Сейчас эти CSV не создаются и CEL не изменяется. Author CLI
принимает только role=author; independent runner отдельный.
До R разрешения config/proof должны явно закрепить оба пути.

Frozen1734 сохраняет старый RAW контракт ставок. Известное
ограничение effective dates 2014 обязательно раскрыть в будущем
R report/manifest. Исправление ставок C105/61cff не переносится
в frozen1734 и baseline не переписывается. R_ONLY_NO_V неизменен.

Автор лично повторил после marker:
`python3 -m pytest tests/diap/test_s5_1734_r_only.py -q -k 'phase_and_worker_claim_lifecycle or worker_request_exact_parent_cache_crossbindings'`
— 14 PASS, 68 deselected, 0.62s. Это targeted lifecycle/request
проверка; она не заменяет финальную независимую полную matrix.
AST: only 327/35, io 226/42, runtime 196/32, collector 161/49,
artifacts 225/32 (строки/максимум функции), все ниже 500/60.
SHA only после marker:
747382c7d634270d3976e63caabe740ba764e7358f0589bbbfe831e5f65bd963.

## Финальное независимое подтверждение codeleaf

`python3 -m pytest tests/diap/test_s5_1734_r_only.py -q`
— checker лично: 82 PASS in 240.18s, exit 0.
Test SHA256:
e10b13084c7b34cb17aab265576f389f6bac52dd0c6c74ad2899637e5f6c6acb.
Проверены все 22 описания и полный own20/native/collector proof.
Baseline activation: excluded 262, mixed periods 24, growth 571,
relative 28662, fractional 818, netting 0.0003330000000000069.
Эти synthetic counts не являются результатами R или новой гипотезой.

Исходники заморожены. Author codeleaf готов к личной проверке parent.
Независимый PASS разрешает передать код, но не запускает real R22:
до отдельного parent GO неизменны запреты market/aliases/permissions/V.
Коммит выполняет parent, автор не коммитил и не правил тесты.
