# S5/1734: metadata перед author22/own22 — PENDING, НЕ GO

Только reviewable инструкция. Сейчас не создаются active JSON,
aliases, cache для R, market FD, CEL, authority или R/V callbacks.
Parent combined209 CHECK идёт отдельно; при FAIL этот лист ничего
не разрешает. Source4/test127 freeze сохраняется.
Stagebuilder отсутствует: ниже схема ручной будущей подготовки
root, не новая исполняемая реализация и не выполненные команды.
Все команды — из /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap
в ветке gl3-v-diap, не из основной/чужой рабочей копии.
Лист уточняет прежний R22_WORKFLOW_PENDING после реализации:
новый own CLI уже существует; старый reference CLI всё ещё DENIED.
Наличие нового CLI не снимает отдельный запрет execution до GO.

## 1. Нецикличный порядок commits

S — отдельный codeleaf commit после parent82+127 PASS.
В S уже находятся final production16, test closure6 и review.
SHA source-файлов берутся из S, а не из последующего metadata commit.
Журнал личного combined CHECK сохраняется permanent; raw SHA и
checker proof SHA фиксируются отдельно. Proof7830607d… — текущий
checker artifact, не утверждение о ещё не завершённом parent209.
Если metadata proof обновлён root, фиксировать новый raw SHA явно.

Затем для author: M_A=config+R-baseline+proof commit;
A_A=отдельный parent approval commit. Ни config, ни proof
не содержат SHA собственного M_A/A_A; source_commit=S уже известен.
Внешний A_A и raw approval SHA передаются в CLI извне config.
Author proof bytes/SHA/commit проверяет root отдельным CHECK:
старый author authorize его не читает и не связывает автоматически.

Только после author22 SUCCESS и saved artifact PASS можно создать
own metadata: M_I=config+proof с настоящим author_pass;
A_I=отдельный independent parent approval commit.
Own approval содержит raw SHA proof из M_I; обе commit/SHA пары
передаются own CLI извне. Это не самоссылка: M_I предшествует A_I.
Нельзя заполнить author_pass выдуманными hashes до author22.

После каждого approval root отдельно решает execution GO/slot.
Metadata CHECK/commit не являются execution GO или V permission.

## 2. Предлагаемые новые metadata paths (сейчас отсутствуют)

Все state-пути под docs/plany/diap/:

Author:
state/s5_1734_R_author_01_config.json
state/s5_1734_R_author_01_proof.json
state/s5_1734_R_author_01_approval.json

Own:
state/s5_1734_R_independent_01_config.json
state/s5_1734_R_independent_01_proof.json
state/s5_1734_R_independent_01_approval.json

Отдельный R-only baseline artifact:
state/s5_1734_R1734_baseline.json. Только28 полей R/R1/R2+R_mera
и их provenance. Источник root подтвердил: cel/reestr.csv,
его header целиком R-only, нет V_*; не таблица V/ворот.
Raw CSV SHA256:
855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea.
Ровно row nomer=1734,hash=d25323b9e92b479c,
sha_koda=808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8.
Author лично проверил SHA/единственность/identity и спроецировал
только разрешённые28 полей этой строки. Финансового пересчёта нет.
До codeleaf commit/root209PASS активный baseline JSON не создавать.
Не подставлять0,NaN,'-' или тестовые числа вместо этих строк.

Точный template config.baseline (формат registry сохранён):

```json
{
  "R_sharpe_ew": "2.927637",
  "R_sharpe_ew_252": "2.931105",
  "R_dohodnost_pct": "2.368632",
  "R_prosadka_pct": "-2.087360",
  "R_dolya_pribylnyh_dnej_pct": "51.647619",
  "R_ekspoziciya_pct": "2.952253",
  "R_sdelok_vhodov_v_god": "27.451097",
  "R_n_dnej": "1760",
  "R_vhodov": "3267",
  "R1_sharpe_ew": "3.079809",
  "R1_sharpe_ew_252": "3.085938",
  "R1_dohodnost_pct": "2.615957",
  "R1_prosadka_pct": "-1.767082",
  "R1_dolya_pribylnyh_dnej_pct": "50.701418",
  "R1_ekspoziciya_pct": "2.761387",
  "R1_sdelok_vhodov_v_god": "27.000000",
  "R1_n_dnej": "1004",
  "R1_vhodov": "1836",
  "R2_sharpe_ew": "2.850442",
  "R2_sharpe_ew_252": "2.850768",
  "R2_dohodnost_pct": "2.038941",
  "R2_prosadka_pct": "-1.754097",
  "R2_dolya_pribylnyh_dnej_pct": "52.698272",
  "R2_ekspoziciya_pct": "3.205731",
  "R2_sdelok_vhodov_v_god": "28.052423",
  "R2_n_dnej": "756",
  "R2_vhodov": "1431",
  "R_mera": "0.106443"
}
```

Это prose template, не созданный state JSON и не новая R-оценка.
В будущем baseline artifact сохранить source path/CSV SHA,
row identity/hash/codeSHA и список28 имён. Его собственный raw SHA
станет baseline_provenance.sha256 в proof после отдельной записи.

Новые OUT под canonical data/run:
diap_s5_1734_R_author_01 и diap_s5_1734_R_independent_01.
Они/cache/runtime до GO отсутствуют; создавать их должен launcher.
run_id у own отличается от author и всех предыдущих запусков.
CSV allowlist после GO:
cel/prosmotry_s5_1734_frozen_R_S5.csv и
cel/prosmotry_s5_1734_frozen_R_independent_S5.csv.
Сейчас эти CSV не создавать и canonical CEL не менять.

## 3. Сборка config: разрешённые metadata операции будущего этапа

Оба config имеют ровно A.KEYS из s5_1734_r_only.py; собственный
validator C проверяет independent САМ, без подмены role на author.
schema1/stageR_ONLY, canonical gl3-v-diap root/branch,
revision675b014c58c5843ed1e50a19c22d2a11abac2409,
engine SHA808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8,
closure SHAd5eafd2bcf7ac9cb94a319ef27eddcce0c550e52ac5c8e21683491cd27afbb88,
size.74/K20/M10/razrabotka/end2021-12-30/17fixed tickers.
Windows включительные: R2015-01-01…2021-12-31,
R1…2018-12-31 включительно, R2 с2019-01-01.
Это не reader permission на31.12.2021: cutoff отдельно30.12.2021.

Descriptors=A.fixed_descriptors(), exact base+01…21 и полный SHA;
без изменения params/порядка/размера. Source map:
author=A.source_hashes() семь; own=C.source_hashes() шестнадцать.
Own дополнительно проверяет frozen reference12 по bfa50e5f2.
Все16 должны совпадать с checker production_source_sha256,
codeleaf S и текущими неизменными bytes до начала обоих RUN.

Route keys ровно22 из A.relative_inputs(). Metadata preparation
может получить absolute target.resolve и os.stat(dev,ino,size,
mtime_ns); не открывает parquet/не читает цены/объёмы/финансы.
Alias — будущий OUT/runtime/relative_path, goals — canonical
ROOT/relative_path. Сейчас alias не создавать. Изменённая identity
перед RUN требует нового рассмотрения metadata, не тихого refresh.

Goal CSV отдельно raw SHA и exact12 values, никаких правок:
S5 targets1.28/1.8/-1.9/57.8, S6 2.06/3.7/-4.7/61.4.
Packages=A.package_imports() с approved roots/origins/versions;
не импортировать numerical engine для получения config.

Cache context у own exact3 keys (можно тот же у author):
effective,synthetic_proof_sha256,synthetic_fixture_sha256.
Effective — восемь реально подтверждённых полей compiler proof:
DISABLE_JITFalse,CPU_NAME/CPU_FEATURESNone,OPT3,
LOOP_VECTORIZE1,SLP_VECTORIZE0,host_cpu,host_features.
Без CACHE_DIR. Брать из завершённого genuine synthetic proof,
не печатать придуманную CPU строку и не компилировать рынок для fit.
synthetic_proof_sha256 — raw SHA доказательства калибровки;
synthetic_fixture_sha256 — его искусственного набора.
Это НЕ заранее известный digest настоящего R-market.
Real selected-market SHA появится после отдельно разрешённого чтения.

Baseline config содержит ровно9 RE.POKAZ9 полей для каждого
R/R1/R2 плюс R_mera (28), сохраняя исходные форматированные значения.
SHA baseline artifact и selected input/code provenance в proof;
никакого R-выбора/смены порогов после ознакомления с результатами.

## 4. Author proof/approval и готовые CHECK команды

Author proof — отдельный reviewable документ: source_commit=S,
source7/source16/frozen35/descriptors/goal SHA+values, config canonical
SHA, R-baseline28 provenance, routes identities, synthetic compiler
proof, raw parent209 log SHA и checker verdict/proof SHA.
Ограничения обязательны: frozen RAW IRAO direct/indirect unit-gap,
2014 key-rate effective dates; C105 patch не переносится.
Это RAW-equivalence, не экономическая сертификация старых39/OOS.

Approval у author EXACT7 keys:
schema=1,issuer=parent,stage=R_ONLY,run_id,
config_sha256=A.sha_json(config),allowed_ids=list(A.IDS),
source_sha256=A.source_hashes(). Нельзя добавлять role/proof_sha:
старый validator их отвергнет. Поэтому proof CHECK отдельный,
с сохранённым parent решением, raw SHA и exact bytes из M_A.

Ниже команды существуют, но файлы/EXACT_* пока не готовы.
Выполнять root только после разрешения metadata stage:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_only.py --validate-config docs/plany/diap/state/s5_1734_R_author_01_config.json
```

Raw proof bytes/SHA/commit CHECK без финансовых вызовов:

```sh
python3 -I -B -c 'import hashlib,subprocess,sys; from pathlib import Path; p=Path(sys.argv[1]); b=p.read_bytes(); assert hashlib.sha256(b).hexdigest()==sys.argv[2]; assert b==subprocess.check_output(["git","show",sys.argv[3]+":"+p.as_posix()]); subprocess.run(["git","merge-base","--is-ancestor",sys.argv[3],"HEAD"],check=True); print("AUTHOR PROOF BYTES PASS; no R permission")' docs/plany/diap/state/s5_1734_R_author_01_proof.json EXACT_AUTHOR_PROOF_RAW_SHA EXACT_M_A_FULL40
```

Parent отдельно сверяет содержательные config/source/input/baseline
crossbindings proof, source bytes из S и сохранённый combined PASS.
Только byte CHECK этого не доказывает. После A_A commit:

```sh
python3 -I -B -c 'import json,sys; from pathlib import Path; sys.path.insert(0,"docs/plany/diap/krugi"); import s5_1734_r_only as A; print(A.authorize(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2],sys.argv[3],sys.argv[4]))' docs/plany/diap/state/s5_1734_R_author_01_config.json docs/plany/diap/state/s5_1734_R_author_01_approval.json EXACT_AUTHOR_APPROVAL_RAW_SHA EXACT_A_A_FULL40
```

Это metadata CHECK, не запуск. Отдельная будущая команда после GO:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_only.py --run docs/plany/diap/state/s5_1734_R_author_01_config.json --approval docs/plany/diap/state/s5_1734_R_author_01_approval.json --approval-sha EXACT_AUTHOR_APPROVAL_RAW_SHA --approval-commit EXACT_A_A_FULL40
```

## 5. Между author и own: обязательный stop/check

После author saved-only:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_only.py --verify-artifacts data/run/diap_s5_1734_R_author_01
```

Root подтверждает22 SUCCESS,baseline equivalence, ARTIFACT PASS,
source/native35/fresh cache unchanged, direct+indirect IRAO trace,
нет phase error. Сохраняет raw SHA result.json и inputs.json.
При ERROR/INTERRUPTED не подставлять own attestation PASS.
Не повторять историю для подготовки metadata/годов/сравнения.

Только после этого materialize own config/proof в M_I.
Author run_id/OUT/resultSHA/inputsSHA уже реальные и известные.
Нельзя изменить исходные author OUT/ledgers/metrics для согласования.

## 6. Own proof/approval: точная машинная схема

Proof EXACT15 keys из C.PROOF_KEYS:
schema,stage,role,run_id,config_sha256,source_sha256,
descriptor_sha256,goal_sha256,goal_values,baseline_sha256,
baseline_provenance,cache_context_sha256,author_pass,parent_check,
limitations.
Values schema1/R_ONLY/independent/configbound; goal_values=C.GOALS,
baseline_sha=C.sha_json(config.baseline), cache_context_sha аналогично.
baseline_provenance={path,sha256,description_id:'1734',fields:sorted28}.
Path — новый canonical R-only baseline artifact, не вся таблица V.

author_pass EXACT9 keys:
stageR_ONLY,roleauthor,run_id,out,result_sha256,inputs_sha256,
actual_calls22,status'ARTIFACT PASS',all_terminal'SUCCESS'.
Own run_id != author_pass.run_id. OUT — canonical author prefix.
Parent attests успех; own payload не читает author до сохранения
всех своих результатов и отдельного saved comparison.

parent_check EXACT6 keys:
codeleaf_commit=S,tests_sha256,synthetic_log_sha256,verdict_sha256,
statusPASS,source_sha256=source16. tests_sha256 — согласованный
полный test-proof closure digest, не произвольно SHA одного файла.
limitations ровно C.LIMITATIONS, без изменения текста/смысла.

Own approval EXACT9 keys:
schema1,issuerparent,stageR_ONLY,roleindependent,run_id,
config_sha256,allowed_ids22,source_sha25616,proof_sha256.
proof_sha256 — raw bytes SHA proof, НЕ sha_json(proof).
Сначала M_I, затем A_I, никаких self-referential commit fields.

Команды root после metadata review/commit, ещё НЕ RUN:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_independent_run.py --validate-config docs/plany/diap/state/s5_1734_R_independent_01_config.json
python3 docs/plany/diap/krugi/s5_1734_r_independent_run.py --check-authority docs/plany/diap/state/s5_1734_R_independent_01_config.json --approval docs/plany/diap/state/s5_1734_R_independent_01_approval.json --approval-sha EXACT_OWN_APPROVAL_RAW_SHA --approval-commit EXACT_A_I_FULL40 --proof docs/plany/diap/state/s5_1734_R_independent_01_proof.json --proof-sha EXACT_OWN_PROOF_RAW_SHA --proof-commit EXACT_M_I_FULL40
```

Здесь CLI действительно проверяет обе committed bytes/SHA/ancestry,
роль/closure/config/proof bindings, canonical worktree/branch.
Это право проверить authority, не разрешение начать R по этому листу.
Будущая команда только после нового GO и свободного слота:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_independent_run.py --run docs/plany/diap/state/s5_1734_R_independent_01_config.json --approval docs/plany/diap/state/s5_1734_R_independent_01_approval.json --approval-sha EXACT_OWN_APPROVAL_RAW_SHA --approval-commit EXACT_A_I_FULL40 --proof docs/plany/diap/state/s5_1734_R_independent_01_proof.json --proof-sha EXACT_OWN_PROOF_RAW_SHA --proof-commit EXACT_M_I_FULL40
```

## 7. После own: только saved checks, без третьей истории

```sh
python3 docs/plany/diap/krugi/s5_1734_r_independent_run.py --verify-artifacts data/run/diap_s5_1734_R_independent_01
python3 docs/plany/diap/krugi/s5_1734_r_independent_run.py --compare-saved data/run/diap_s5_1734_R_independent_01 --author data/run/diap_s5_1734_R_author_01
```

Ожидается SAVED COMPARISON PASS по22, не DEFERRED.
DEFERRED сохраняет own bytes и не даёт финансового PASS.
Root проверяет два CSV отдельно:22+22 actual callbacks максимум
здорового stage, START/SUCCESS не две попытки; ошибки/прерывания
тоже сохраняются. Baseline mismatch:1ERROR+21NOT_RUN безfakeSTART.
Не overwrite/resume/worker replay; новый retry только новым OUT,
run_id и отдельным решением, с учётом уже фактических calls.

Книги/6метрик/годы/W5/IRAO уже сохранены перед compare.
Не менять ставки/IRAO/размер/21операцию для спасения совпадения.
Этот workflow не содержит V-stage, nativeVguard,21committedlocks,
canonical CELlink/propusk и не меняет39/OOS/пару отбора.
Любая V диагностика — отдельный review/authority после R-proof.
