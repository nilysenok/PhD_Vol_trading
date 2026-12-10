# S5/1734 frozen preparation: author

Свои дефекты после первого review: manifest semantic fields не проверялись;
worker проверял SHA только после импорта; bootstrap доверял произвольному
site-packages и пустому списку пакетов. Checker воспроизвёл выполнение
подложенного body только в pytest tmp. Исправление и доказательства ниже.

Область: только pure code/metadata. Ни R, ни V, ни guard,
ни реальные пропуска/замки не запускаются и не создаются.
Runtime output: подготовительные01/02 сохранены без перезаписи;
после отдельных разрешений parent окончательный pure snapshot03.
data/run/diap_s5_1734_frozen_prepare_03 — accepted author preparation.

## G1 — Маршрутизация разобрана до мутаций
CHECK: source-only review старых D.ROOT/RE.ROOT/VO._kommit_git.
EXPECT: честный ROOT/path/git/import plan, без monkeypatch.
EVIDENCE: ROOT=resolve(__file__).parents[2]; canonicalCELsymlink
сам по себе несовместим с native _kommit_git.relative_to(frozenROOT).
Parent отправлен reviewable план explicit canonical commit callback
через штатный аргументkommit, а не подмену ROOT/guard/SHA.
Изолированный .git/ссылки/route пока не создавались.

## G2 — 32 точных engine blobs,31-файловый SHA
CHECK: python3 docs/plany/diap/krugi/s5_1734_frozen_prepare.py --prepare
EXPECT: immutable32gitblobs,engineSHA808f99…,closureSHAd5eafd…;
нет данных/.git/пропусков,exclusive новый output.
EVIDENCE: pureprepare03 exit0 SNAPSHOT PASS:31engine,32engineclosure,
35fullclosure,21neighbours,market_calls0,routingUNAPPROVED.
Native D.sha_koda() естественно равен808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8.
Три aux: luchshij_c_ustoj,portfel,tekst; последний — обязательный
транзитивный импортPF. Все извлечены точными blobs commit675b014…,
вне31enginehash. Engineclosure32SHA=d5eafd… совпал сreview.

## G3 — Каноническая база и21полное описание
CHECK: prepare metadata и отдельный --verify-snapshot.
EXPECT: base d25323b9e92b479c,size0.74,K20;
ровно21предзаданныйhash/полныйop,старыйnormalizer.
EVIDENCE: exit0 --verify-snapshot; base d25323b9e92b479c,
21ordered предзаданныйhash, каждый полныйcanonicalop=size0.74/K20.
Генерация в fresh python-I-B: родные U.sosedi дают15,
6добавок ровно по прежней предзаписи; V.normalizovat старый.
Показатели/корреляции/история при генерации не считались.

## G4 — Manifest fail closed
CHECK: Python subprocess вызов --validate-authorization,
assert returncode==2 and stdout.startswith('DENIED:'); outer exit0.
EXPECT: отказ: нет R-proof/independent verdict/подписи/
одобренногоrouting и canonical21-lockcommit. Реального пропуска нет.
EVIDENCE: exit0 EXPECTED DENIAL PASS; отсутствуют routing_approval,
r_proof_sha256,independent_verdict_sha256,parent_signature,
canonical_permission_commit,canonical_21_lock_commit,approvedrouting.
Ни подпись, ни пропуск, ни guard не имитировались.
Подготовительный validator вообще не имеет executor;
даже произвольно заполненные поля не выдают разрешения.

## G5 — Лимиты и source isolation
CHECK: --verify-snapshot и compile/AST<=500/60.
EXPECT: source SHA, пути всех localmodule только frozen,
fresh subprocess -I, без текущегоengine/modulecache.
EVIDENCE: --verify-snapshot exit0; compile/AST exit0:
prepare239/31,contract89/35,worker87/33 (строки/макс.функция).
Во всех13фактически импортированных localmodules реальные
__file__ и SHA принадлежат snapshot; static closure35фиксирован.
NumPy/pandas/pyarrow/numba origins+versions зафиксированы отдельно
в package_imports.json; явно добавлен только внешний user-site,
без выполнения .pth, без текущегоengine/modulecache.

## G6 — Независимый checker следующего листа
CHECK: независимый synthetic/code/descriptor audit (назначает parent).
EXPECT: PASS до любого R; после него отдельное разрешение.
EVIDENCE: checker c100_102_audit назначен, воспроизвёл три дефекта
и добавил27puretests. После исправления автор повторил полный
suite:27passed in10.26s. Финальный verdict checker пока pending.

## G7 — Manifest semantics и immutable03 cross-bindings
CHECK: `python3 -m pytest tests/diap/test_s5_1734_frozen_prepare.py -q`
EXPECT: mutated engineSHA/size/K/ordered21/полныйop иfakegrant отвергнуты.
EVIDENCE: exit0,27passed in10.26s. validate_manifest_constants
проверяет все identity/size/K/21/status/permission constants;
validate_bundle_bindings связывает selected/base/21ops/engine/
nativeROOT/пакеты/версии/цели и исходные artifactSHA.
Immutable manifest03 SHA=a30301… проверяется отдельно.
Старые wrapperSHA атрибутируются точно как ORIGINAL03:
не сравниваются с исправленным текущим executor и не выдают
разрешение на новый запуск. validate_authorization всегдаDENIED.

## G8 — Проверка доверенных blobs ДО исполнения
CHECK: тот же полный27-case suite, включая modified body и
forged self-consistent snapshot sentinel tests.
EXPECT: ни один подложенный body не исполняется.
EVIDENCE: exit0,27PASS. Worker вызывает validate_runtime до
вставки engine path и любых engine/third-party imports.
Доверие идёт от git675b014…/31SHA808f…/32closure d5eafd…,
а не от самосогласованного входногоsnapshot. Все35gitOID,
побайтныеSHA,flags,counts,physical nonsymlink paths иextra/cache
проверены; пустой реальный cache остаётся единственным исключением.

## G9 — Доверенные внешние пакеты ДО исполнения
CHECK: тот же suite, включая fake numerical-package allowlist.
EXPECT: временный site-packages/packages{} не исполняет fakeNumPy.
EVIDENCE: exit0,27PASS. Exact site.getusersitepackages().resolve(),
обязательные четыре numpy/pandas/pyarrow/numba origins+versions,
PathFinder и distributions(path=[approvedroot]) проверяются до
добавления пути и до исполнения пакетов. .pth не исполняются.

## G10 — Строгий post-verifier исходного03 после27PASS
CHECK: `python3 docs/plany/diap/krugi/s5_1734_frozen_prepare.py --verify-snapshot`
EXPECT: PASS без записи в03, без рынков/guard/R/V.
EVIDENCE: exit0 SNAPSHOT PASS engine31/engineclosure32/full35/
neighbours21/market_calls0/routingUNAPPROVED. Saved-only4SHA
snapshot/descriptors/manifest/package_imports равны исходным03.
Compile/AST exit0: prepare346/31,contract95/36,worker88/33,
все файлы<=500 и функции<=60.

Перед исправлениями по разрешению parent сохранены точные
старые3source bytes и source_sha256.json в
data/run/diap_s5_1734_frozen_fix_trace_01; послефикса SHA3PASS.
Ни01/02/03,ни тесты,ни старыеCEL/engine/чужие копии не менялись.
Новый snapshot и исторические расчёты не создавались.

Callback относится к U.ustoj/VO.otkryt, не к D.vorota.
Старый U.ustoj жёстко вызывает15соседей иD.zagruzit;
будущий21+boundedfactory требует отдельного auditedorchestrator
ПОСЛЕ неизменного U._proverit. Здесь orchestrator/callback
не реализованы, маршрутизация и весь R/V остаются NO_GO.

## Ошибки чистой подготовки: без финансовых попыток

1. Prepare01: exit1, worker python-I не видел user-site NumPy:
`ModuleNotFoundError: No module named 'numpy'`.
Сохранены01snapshot/selectedmetadata и исходный stderr в tool evidence;
01не перезаписывался и не очищался.
2. Prepare02: isolated imports и21описание получены, затем exit1:
`ValueError: Runtime file set changed`. Причина установлена:
Numba при импорте njit(cache=True) создаёт ПУСТОЙ __pycache__,
хотя python-I-B не создаётpyc. В нём0файлов — проверено saved-only.
02snapshot/descriptors/manifest сохранены без изменений.
3. Parent разрешил03: validator допускает только пустую реальную
nonsymlink __pycache__директорию. Любой её файл,extra source,
link либо примесьcurrentengine остаются отказом. Exit0.
Это исправление ложного metadataexpectation, не ослабление
финансовых тестов/guard. Во всех трёх подготовках market_calls0.

## Артефакты03 и дальнейшие границы

Пути относительно data/run/diap_s5_1734_frozen_prepare_03:
- snapshot.json SHA=db4b9e409695691bf634342ebe0db76f6f05f79ae590c4721c30e6fd4b748188
- descriptors.json SHA=28d03aa01673a08253df9544cbc26efe3637c27eaf26c4ed54b28b4cb12fca1e
- manifest.json SHA=a30301ddcaac1156abefa8db1552637435aee67e7f465cd37fd3aca5cc218ccc
- package_imports.json SHA=1dd55ae7a888964a857244a8a07d43da5e42ca89c745a04b1ec18ac0ddac76f4

full_closure_sha256 вsnapshot: SHA256canonicalJSONfiles mapping
(полные35sourceSHA/gitblobOID/flags),не алгоритмengine31SHA.
Engine32closure сохраняет исходный отдельный d5eafd… алгоритм.
Ни.git,ниlinks,ниреальныхпропусков/замков вruntimeнет.
В canonicalCEL/чужие копии/engine/guard ничего не записывалось.

Routing-кандидат/API/allowlist/failedcommit behavior/negativecases
полностью вmanifest.routing, statusUNAPPROVED. Точный callback:
kommit(files:list[Path],message:str)->(bool,str), настоящий commit
толькоcanonicalvorota_zamok.csv со всеми21locks ДО V;
oldguard обязан сам пройти полным808fSHA, дополнительный
validator только усиливает bindings. Сам callback здесь не создан.
Ни ROOT,ни SHA,ниguard/globalE не менялись.

Дополнительный source-only риск: старый D.zagruzit сначала
хэширует целыеparquet, затрагивая запрещённые будущиеbytes.
Futureinputproposal: native boundedreaders+sobrat_rynok,
selected-onlyprovenance,дляV роднойD.vorota; не monkeypatch.
Этот путь требует отдельного audit/разрешения и сейчасUNAPPROVED.

Будущий R-proof обязан отдельно traceIRAOboundary2014→2015:
aggregate/все20componentpositions, inheritedseries, rawgapcontribution;
также IRAO вostalnye16 у10component и его влияние на другие16.
Отсутствие directIRAOcarry не доказывает чистоту syntheticindices.
RAW-equivalence не экономическая сертификация, нормализация и
real2015изC103 сюда не перенесены. Trace сейчас NOT_RUN.

На первом этапе было заявлено5/6гейтов подготовки; последующий
checker обнаружил описанные выше три дефекта, поэтому это
не являлось разрешением исполнения. После исправления закрыто
9/10гейтов, G6(финальный независимый verdict) pending.
ЛюбыеR/V остаются отдельным листом/разрешением; автор их не запускал.
