# S5/1734 own R-only orchestration: author GATES

Основание d5214fdb1. Только четыре новых plumbing source-файла:
contract/inputs/evidence/run и этот state. Frozen reference5,
author5, prepare/contract, pure03/trace01 и старые82 не менять.
Рынки/R/V/active authority/aliases/CEL/links запрещены.
Только synthetic tmp; до PASS и отдельного parent GO истории нет.

## Предварительный API до реализации

Согласуется с c100_102_audit; исходники ещё не написаны.
contract.source_hashes()->exact new4+reference5+shared7 closure;
contract.validate_config(config)->strict independent R-only config;
contract.authorize(config,approval,expected_sha,approval_commit,
proof,proof_sha,proof_commit)->metadata authority только после CHECK.
inputs.load_selected(config,native,out)->dict:
market,index_bars,dividends,rate,goals,input_proof,selected_refs.
One bounded public read_* pass, typed selected artifacts до callbacks.
evidence.callback(bundle,descriptor,native)->reference once + own
book-only export уже вычисленных positions, не второй strategy call.
evidence.summarize(bundle,result)->own Q.summarize;
evidence.evaluate/verify/compare_saved: durable save и saved-only.
run.run_schedule(config,bundle,native,out,ledger,baseline,
callback=None,metric_fn=None)->22 ordered IDs,440 paths.
run.launch/worker/validate_request и CLI stage gates.

Authority и proof внешние SHA/commit отдельными CLI arguments;
author authority не разрешает independent. Proof parent подтверждает
author22SUCCESS/artifactPASS; own payload не читает до saved compare.
Статус API: checker согласовал с обязательными уточнениями ниже.
Новый validate_config сам проверяет independent, role не подменяется
на author для использования старого validator. Python callback/metrics
injection только test API, никаких production bypass-флагов.

## Exact schema/proof bindings до кода

Config keyset совпадает с author KEYS по именам, но independent
валидируется собственным кодом, source_map exact16,
OUT prefix diap_s5_1734_R_independent_, role independent,
ledger только prosmotry_s5_1734_frozen_R_independent_S5.csv.
Reference/core параметры,22routes/IDs,baseline28 и windows неизменны.
cache_context exact effective,synthetic_proof_sha256,
synthetic_fixture_sha256; оба64hex — synthetic provenance,
НЕ actual R input hash. Effective exact DISABLE_JITFalse,
CPU_NAME/CPU_FEATURESNone,OPT3,LOOP_VECTORIZE1,SLP_VECTORIZE0,
host_cpu/host_features strings, без CACHE_DIR. Ранний validate
до numerical imports; actual installed/CPU match — bootstrap.
Настоящий R fixture_sha256/market digest появится только после
отдельно разрешённого bounded input pass, не задаётся заранее.

Proof exact keys:
schema,stage,role,run_id,config_sha256,source_sha256,
descriptor_sha256,goal_sha256,goal_values,baseline_sha256,
baseline_provenance,cache_context_sha256,author_pass,parent_check,
limitations.
schema1/stageR_ONLY/roleindependent; six SHA/map fields связаны
с config точным равенством canonical sha_json/values.
goal_values: обе стратегии по six immutable goalCSV values.
baseline_provenance exact keys path,sha256,description_id,fields;
description_id='1734', fields ровно28 sorted config baseline keys;
path canonical docs/plany/diap artifact, SHA64hex. Это R-only
provenance metadata, не чтение строк ворот/V или финансовый RUN.

author_pass exact keys stage,role,run_id,out,result_sha256,
inputs_sha256,actual_calls,status,all_terminal;
stageR_ONLY/roleauthor/actual_calls22/status'ARTIFACT PASS'/
all_terminal'SUCCESS',out canonical data/run/diap_s5_1734_R_author_*;
обаSHA64hex,run_id nonempty. Этот parent-attestation не открывает
author payload до own saved comparison и не заменяет root CHECK.

parent_check exact keys codeleaf_commit,tests_sha256,
synthetic_log_sha256,verdict_sha256,status,source_sha256;
statusPASS,commit40hex,3SHA64hex,source map равен config.
limitations exact two strings:
'frozen RAW IRAO direct and indirect unit-gap scope';
'known 2014 key-rate effective-date limitation; no C105 patch'.

Approval exact keys schema,issuer,stage,role,run_id,config_sha256,
allowed_ids,source_sha256,proof_sha256. Issuerparent; independent;
proof_sha256 — внешний raw bytes SHA, не sha_json документа.
proof/approval проверяются как exact committed bytes с внешними
SHA+commit и ancestry. Никаких active JSON в текущем листе.

run.validate_request(request,approved_config,authority)->request:
request exact config,authority,snapshot,cache; saved equality,
cachepath OUT/cache/numba,phaseR_ONLY,approveddefaults+context,
exactenv/initialempty до numerical import/FD. Worker authority
повторно проверяет external approval и proof и их commits.
Bootstrap namespace существует только в fresh worker, не через IPC.

## Saved root seal API и точная схема

evidence.seal_evidence(out) после result/cache/finalimports,
до full verify и worker_finished; никаких новых финансовых calls.
Root_evidence exact keys schema,stage,role,run_id,config_sha256,
artifacts. Fixed schema1/R_ONLY/independent/configbound.
Artifacts exact paths config.json,authority.json,worker_request.json,
inputs.json,cache_manifest.json,final_imports.json,result.json,
selected/manifest.json, каждый exact raw file SHA.
verify сверяет root saved bytes, request/config/authority identities,
snapshot35 inventory/source SHA в OUT и actual saved cache files.
Не обращается к current worktree source bytes/goals/config или
validate_config; старый output проверяется по своим saved facts.
Lifecycle log/claim/finished/failure допускаются отдельно от seal,
поскольку log/finished появляются после worker verifier.
Case/selected inventories exact, root extra members отвергаются.
Callback также сохраняет relative_timestamps общего market grid;
series selected inputs сохраняют index/dtype/name и повторныйdigest.
Saved comparison сверяет full native metric keyset, timestamps17,
positions17,20childpositions, daily book и weighted child journal,
после собственного fullsave. Parent-attested author OUT/result/inputs
SHA проверяются до чтения author payload; unavailable=>DEFERRED.

## G1 Exact schema/source/proof/authority
CHECK: новая независимая synthetic negative matrix.
EXPECT: deny unknown/V/changed role/paths/size/K/goals/source/proof.
EVIDENCE: PENDING.

## G2 Selected inputs
CHECK: actual synthetic FD/parquet/CSV fixtures.
EXPECT: один свой bounded pass, raw index/DPS до own callback,
typed no-None, selected refs/hash до START, no native trading fallback.
EVIDENCE: PENDING.

## G3 Invocation independence
CHECK:22 schedule spy + native financial poison integration.
EXPECT: один reference evaluate на центр,440 own children,
shared ETL/bootstrap/normalizer явно, никаких native E/CP/I/P денег.
EVIDENCE: PENDING.

## G4 Money/output
CHECK: own aggregate book/export, weighted-child W5/netting,
RAW IRAO/direct-relative, reference golden и saved output inventory.
EXPECT: все own результаты сохраняются до author comparison.
EVIDENCE: PENDING.

## G5 Lifecycle
CHECK: launch/claim/worker/phase/baseline/outcomes negative cases.
EXPECT: START до callback, один terminal, immutable fresh OUT,
нет финансового START в pre-callback failure; no retry/resume.
EVIDENCE: PENDING.

## G6 Saved-only
CHECK: missing/extra/hash/binding negatives и callback/I/O poison.
EXPECT: verify/compare без финансовых вызовов; author absent DEFERRED,
own artifacts неизменны, не повторять историю ради сравнения.
EVIDENCE: PENDING.

## G7 Parent/limits/scope
CHECK: parent обе matrices PASS, source manifest и500/60.
EXPECT: только после этого metadata stage + отдельное execution GO.
EVIDENCE:0 real R/V/market FD/aliases/CEL/authority/git mutations.

## Первый кодовый checkpoint

Четыре новых модуля импортируются в fresh -I -B без numpy/pandas/
pyarrow/numba/c_* imports. Exact source closure16, CLI --help PASS.
Лимиты первого checkpoint: contract167/31, inputs91/40,
evidence196/22, run146/34 (строки/максимум функции);
последующие self-review additions повторно проверить до freeze.
Immutable12 (reference5+shared7) отдельно сверены git bfa50e5f2:
PASS. Никаких изменений этих файлов или старых82 автор не делал.

Первый личный прогон новых pure tests:50 PASS,8 fixture FAIL2.48s.
Восемь одинаковых ошибок — readonly gitshow stub знал только
synthetic approval/proof, а validate_frozen_sources дополнительно
проверяет immutable12. Checker воспроизвёл и дополняет fixture
реальными заранее прочитанными bfa blobs, не мокирует проверку.
Автор тесты не меняет и критерии не ослабляет.
Ранее исправлен same-bytes SHA committed_json: хэшируется именно
content, который парсится/сравнивается с committed bytes.

На момент первого50/8 checkpoint финансовые reference вызовы
ещё не запускались автором. Следующий59-test запуск уже включал
actual synthetic FD/native-financial-poison callback (см. уточнение
ниже); это только искусственные цены/даты и временные артефакты.
Реальных R/V/market FD/active metadata/CEL/aliases по-прежнему0.

## Source freeze для actual synthetic integration

Новая matrix после fixture-fix: автор лично59 synthetic PASS19.46s.
Последний59-й тест уже actual synthetic FD/native-poison callback;
ранняя маркировка «pure59» неточна. Исторических данных/FD не было.
Далее checker расширил matrix до77 случаев:76 short PASS и
ранний actual FD/native-financial-poison integration PASS.
Следующий stage22 synthetic на двух датах и rich callback
ещё проверяются; это не финальный PASS всего codeleaf.
Автор не запускает параллельно их повтор/старый full82.

Четыре body заморожены до завершения checker integration:
contract c074aff7ed2c631ac2f78c0ddaa6dbc70ed7a6c14d6b5bbb280a903435fc68aa
inputs d6d39b686af86999b08cd2e6fb2ef3d12b05446d41b014a332c3e43267ed3103
evidence a1bd72cfe73299177b54ecd020cc959243d375e8815d88481b14350cc55a82f0
run 2a0cdde6e1f693988427c0fd28fb820143ce0a242135b2af3fe657a7e6034cac

Дополнительно до freeze: strict synthetic cache provenance keys
и compiler options на metadata stage; relative timestamps;
physical saved-parent guard; root evidence seal; full saved
metric/timestamp/weighted-journal comparison. Финансовые формулы
reference5 и старый author5 не менялись.

Checker rich+saved helper завершён PASS117.59s:22 genuine tmp
input FDs, rich reference callback под native financial poison,
затем22 own synthetic callbacks/440children; root/case verify и
DEFERRED отсутствующего author PASS. Это synthetic evidence,
не R22 и не новые trials в canonical CEL. Новые saved/lifecycle
negatives ещё дописываются, финальный CHECK пока не объявлен.

## Два воспроизведённых publisher-schema дефекта

Checker показал public validators: пустые selected_refs={} при
matching inputs/manifest принимались; aggregate AFLT array len1
при timestamps len2 также принимался. Это ошибки проверки writer
schema, не финансовый результат и не гипотетическая смена угроз.
После окончания первого freeze исправлен только новый evidence:
full22 reference set/input proof hashes; decoded f8 aggregate units,
timestamps/children/events/features/relative array lengths и actual
position_sha256. Own signal/money/reference код не менялся.
Evidence теперь380строк/max39функция, SHA256:
8cd8085403f873b4eca9f663afbe24c45b80f4f873c74680bbe7adde65b12c31.
Остальные три frozen hash прежние. Второй freeze продолжается
до новых negative/positive результатов. R/V/active authority0.

## Финальный freeze и предисполнительные metadata

После воспроизведённых двух G1 negatives добавлены только guards:
own run_id отличается от author_pass.run_id; pure approval validator
принимает только64hex proof SHA. Итоговые source4:
contract190/32 SHA5fd55ea683e169fa1342a30a63de0854673de007ea451af4d56081e13d610740
inputs91/40 SHAd6d39b686af86999b08cd2e6fb2ef3d12b05446d41b014a332c3e43267ed3103
evidence384/39 SHAb6213b3abc62bd0ad45ca93d32e86cb7d562fcbefb0ecbc5b7146843a401a7ad
run147/34 SHA2a0cdde6e1f693988427c0fd28fb820143ce0a242135b2af3fe657a7e6034cac

Checker full123 PASS259.31s и4targeted saved quantity negatives
PASS без strategy rerun; own22/native22 saved comparison PASS.
Финальная127 matrix и test/helper/source freeze переданы root;
parent combined82+127 идёт отдельно. Автор его не дублирует.
Checker durable proof raw SHA:
7830607d325cbe06b26047fcd40109bde127cf8b00358c35b51ca6a782707da3.
В нём production source16 и test proof closure6, не только127test.
G7 остаётся PENDING до личного parent combined PASS/коммита.

Подготовлен только текст zadaniya/S5_1734_R22_METADATA_PENDING.md:
S source commit→M config/proof commit→externalA approval commit.
Author proof проверяется root отдельно; own proof/approval имеет
готовый machine CHECK CLI. Own metadata возможны лишь после
реального author22 PASS с настоящими result/input raw SHA.
Никаких active JSON/authority/aliases/RFD/cacheR/CEL создано не было.
Исторический GO остаётся отдельным будущим решением root.

Root подтвердил R-only baseline source cel/reestr.csv (нет V_*),
raw SHA855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea.
По отдельному разрешению проверены row1734/hashd25323b9e92b479c/
engine808f… и только28 полей R/R1/R2+R_mera этой строки.
Их точные registry strings внесены в Markdown metadata template;
никакого финансового пересчёта или active baseline JSON не было.
Source4/test127 freeze и запрет R/V/active authority неизменны.
