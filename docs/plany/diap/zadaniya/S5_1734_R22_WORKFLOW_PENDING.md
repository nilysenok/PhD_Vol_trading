# S5/1734: будущий R22 workflow — PENDING, НЕ РАЗРЕШЕНО

Это документация следующего шага, не authority и не разрешение R/V.
Активные config/proof/approval, input aliases, CEL и пропуска этим
листом не создаются. Исходники R_ONLY остаются заморожены.
Основание — ROUTING677dd3abe и независимые 82 synthetic PASS.
Личный parent CHECK ещё является отдельным обязательным условием.

## 1. Что должно завершиться до подготовки authority

1. Parent лично выполняет полный synthetic CHECK и коммитит точную
   проверенную версию codeleaf/tests/review. Synthetic PASS означает
   только готовность к следующему review, не исполнение R.
2. Отдельный небольшой лист реализует историческую проводку own
   orchestrator/authority CHECK. Текущий own historical CLI disabled.
   Author R22 не запускается раньше его независимой готовности.
3. Новый own leaf проходит synthetic tests и личный parent CHECK.
   Независимый runner использует собственные signals/selection,
   relative/growth/executor/book/W5/IRAO и отдельный authority gate;
   shared boundary: frozen runtime/bootstrap, bounded raw readers,
   canonical normalizer/metadata. Own торговые решения, dividend
   mapping, деньги, metrics/W5/IRAO остаются независимыми.
4. Parent выделяет исторический heavy slot. Сейчас C105 занимает
   два слота; никакого третьего рынка по этому листу нет.

Команда полного root CHECK из корня gl3-v-diap:

```sh
python3 -m pytest tests/diap/test_s5_1734_r_only.py -q
```

Финальная checker версия теста: SHA256
e10b13084c7b34cb17aab265576f389f6bac52dd0c6c74ad2899637e5f6c6acb.
Checker: 82 PASS in 240.18s. Parent повторяет свою точную версию;
при изменении source/test SHA proof обновляется явно до authority.

## 2. Предлагаемые пути будущих metadata (ещё не созданы)

- state/s5_1734_R_author_01_config.json
- state/s5_1734_R_author_01_proof.json
- state/s5_1734_R_author_01_approval.json
- author OUT: data/run/diap_s5_1734_R_author_01
- author CSV: cel/prosmotry_s5_1734_frozen_R_S5.csv
- own CSV: cel/prosmotry_s5_1734_frozen_R_independent_S5.csv

Metadata-пути выше относительны docs/plany/diap/, OUT — корню.
OUT и runtime/cache должны быть новыми, без resume/overwrite.
Own OUT/config/authority оформляются отдельным own leaf; точная
историческая own команда пока unavailable и здесь не выдумывается.

## 3. Содержимое author config: точная текущая схема

Текущий s5_1734_r_only.validate_config требует exact key set:
schema,stage,role,run_id,canonical_root,canonical_branch,revision,
engine_sha256,closure_sha256,descriptor_sha256,descriptors,size,K,
permitted_rezhim,tf,end,windows,tickers,routes,out,ledger,packages,
cache_context,goal_sha256,source_sha256,baseline.

Фиксировано: schema=1, stage=R_ONLY, role=author,
canonical_root=корень gl3-v-diap, canonical_branch=gl3-v-diap,
revision=675b014c58c5843ed1e50a19c22d2a11abac2409,
engine SHA808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8,
closure SHAd5eafd2bcf7ac9cb94a319ef27eddcce0c550e52ac5c8e21683491cd27afbb88,
size=0.74,K=20,permitted_rezhim=razrabotka,tf=M10,end=2021-12-30.

Windows включают обе границы [start,end]: frozen P._okno и own
Q.matrices используют <=end, annualizer прибавляет один день.
R=[2015-01-01,2021-12-31], R1=[2015-01-01,2018-12-31],
R2=[2019-01-01,2021-12-31]. R1 включает 31.12.2018.
Граница reader отдельно end=30.12.2021: бары 31.12.2021
не читаются. Прогрев и RAW carry сохраняют frozen контракт.

Descriptors берутся без изменения из fixed_descriptors():
base и 01…21 в фиксированном порядке, все полные описания и hashes.
Исходный descriptors03 SHA:
28d03aa01673a08253df9544cbc26efe3637c27eaf26c4ed54b28b4cb12fca1e.
source_sha256 — exact семь файлов source_hashes(), не только entrypoint.
goal_sha256 — отдельный SHA celi_chestnyj.csv; цели не меняются:
S5 1.28/1.8/-1.9/57.8, S6 2.06/3.7/-4.7/61.4.

Tickers строго: AFLT,ALRS,HYDR,IRAO,LKOH,LSRG,MGNT,MOEX,MTLR,
MTSS,NVTK,OGKB,PHOR,RTKM,SBER,TATN,VTBR.
Routes ровно22: M10_каждого тикера,imoex,stavka,stavka_cbr,
dividendy,goals. У каждого exact alias,target,identity
{dev,ino,size,mtime_ns}; target — реальный canonical resolve.
Goals остаётся физическим canonical input; остальные aliases только
в новом author OUT/runtime по relative_inputs(), никакого CEL link.
До разрешённого launch это лишь metadata-проект, не ссылки.

Packages — точные approved root/origins/versions bootstrap proof.
cache_context — source/fixture/platform/libs/CPU и independently
pinned effective options из завершённого genuine synthetic proof.
Cold fixture SHA обозначает provenance синтетической проверки,
не заранее известный hash настоящего R-market.
Не получать эти значения дополнительным финансовым warm-run.
Для author и own R отдельные пустые fresh cache с тем же effective
compiler context; никакого копирования synthetic/чужих cache bytes.

Baseline — ровно 28 полей: девять native RE.POKAZ9 для каждого
R/R1/R2 плюс R_mera. Получать только из frozen R-описания1734
с документированным provenance; не читать V-столбцы/ворота целиком.
Никакого нового контроля, подбора или нового baseline после счёта.

## 4. Отдельный proof и parent authority

Proof связывает: commit codeleaf+контракта, source7 и frozen35,
descriptors22 SHA, config canonical JSON SHA, goals SHA/значения,
baseline R provenance, routes physical identity, package/effective
cache proof SHA, личный parent synthetic log/SHA и checker verdict.
Он раскрывает RAW unit-gap IRAO direct/indirect scope и известное
ограничение effective dates ставки2014. Исправление C105/61cff
не переносится в frozen1734; baseline RAW не переписывается.
Proof не содержит V-данных и не выдаёт V-пропуск.

Authority — отдельный parent-written committed JSON, exact:

```json
{
  "schema": 1,
  "issuer": "parent",
  "stage": "R_ONLY",
  "run_id": "<exact author config run_id>",
  "config_sha256": "<sha_json(config)>",
  "allowed_ids": ["base", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21"],
  "source_sha256": "<exact source_hashes() object, not a string>"
}
```

Последнее placeholder-поле при создании обязано быть JSON object;
этот пример намеренно НЕ пригоден для исполнения.
Parent отдельно фиксирует raw SHA256 authority и точный commit,
проверяет ancestry/canonical branch и равенство committed bytes.
Никакая конфигурация сама себе authority не выдаёт.
Сначала metadata review, затем отдельный parent GO на R22 и слот.

## 5. CHECK перед будущим GO, без финансовых callbacks

После создания/коммита metadata parent выполняет:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_only.py --validate-config docs/plany/diap/state/s5_1734_R_author_01_config.json
```

Далее stdlib-only проверка authorize с внешними exact approval SHA
и commit: validate_config, sha_json(config), sha_file(approval),
git show committed bytes, merge-base ancestry, canonical branch.
Точная форма CHECK из корня (EXACT_* пока неизвестны):

```sh
python3 -I -B -c 'import json,sys; from pathlib import Path; sys.path.insert(0,"docs/plany/diap/krugi"); import s5_1734_r_only as R; print(R.authorize(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2],sys.argv[3],sys.argv[4]))' docs/plany/diap/state/s5_1734_R_author_01_config.json docs/plany/diap/state/s5_1734_R_author_01_approval.json EXACT_PARENT_SHA256 EXACT_PARENT_COMMIT
```

Значения прикладываются к будущему metadata review извне config.
--validate-config сам не проверяет authority и не является GO.
authorize тоже не читает proof.json: отдельный parent CHECK обязан
сверить raw SHA proof, exact committed bytes и его config/source
crossbindings. Без этого proof не считается проверенным authority.
Root сверяет независимую готовность own historical CLI до запуска.

## 6. Будущая author команда — НЕ ЗАПУСКАТЬ СЕЙЧАС

Только после всех предыдущих gates и отдельного GO:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_only.py --run docs/plany/diap/state/s5_1734_R_author_01_config.json --approval docs/plany/diap/state/s5_1734_R_author_01_approval.json --approval-sha EXACT_PARENT_SHA256 --approval-commit EXACT_PARENT_COMMIT
```

EXACT_* не подставлять из config автоматически. Launcher создаёт
только свой новый OUT/runtime35/input routes/cache/worker evidence.
Native D/RE.ROOT естественно выводятся из frozen __file__, без patch.
Ни CELlink, ни native V guard/locks/permission здесь не вызываются.

Один bounded R-market; ровно base+21 callback, 440 child paths.
START до callback, baseline equivalence внутри evaluator до одного
terminal outcome. При baseline mismatch один ERROR/EQUIVALENCE,
оставшиеся21 NOT_RUN без START/CSV. Иные actual calls учитываются
раздельно с traceback; никакого автоматического resume/retry.
Каждый реальный callback — одна CSV строка, не START+SUCCESS дважды.

Немедленно сохраняются input selected hashes/FD identities, config,
authority/source/cache/import proofs, payload/metrics/manifests,
outcomes/result, direct IRAO carry и отдельно partial pure feature
trace. raw potential Sob=null/unavailable_public_API; executed
transitions не объявляются сырыми сигналами.

## 7. Saved-only CHECK, затем independent22

Команда root после author, без третьего исторического прогона:

```sh
python3 docs/plany/diap/krugi/s5_1734_r_only.py --verify-artifacts data/run/diap_s5_1734_R_author_01
```

Проверить также 22 terminal statuses и prefix CSV, отсутствие
bootstrap/worker errors, baseline PASS, source35 unchanged,
direct/indirect IRAO RAW limitation и effective-date rate disclosure.
Сохранённые ошибки не удалять; новый retry только новым OUT/run_id
и отдельным parent решением, учесть каждый actual call.

После author PASS и свободного слота — own22 через отдельно
одобренный runner/authority/freshcache. Own comparison включает
все17 timestamp/positions и440 children, деньги/fees/dividends,
relative/growth/selection, W5, R/R1/R2/years, right marks,
IRAO direct/indirect trace и manifests. Shared inputs допускаются
только в явно согласованной bounded ETL/metadata границе.
Own CLI сейчас disabled: эта последовательность пока невыполнима.

Согласованный checker API gap до own readiness: r_io.load_market
возвращает только market/proof; own evaluator требует raw index_bars
и selected dividends. Own orchestrator должен сохранить результаты
публичных bounded read_* за один свой input pass, собрать standard
market через D.sobrat_rynok и передать собственные index/DPS.
Готовые native ind_izm/div/zapret нельзя принимать за независимое
торговое решение. Отдельный own codeleaf закрывает этот gap до R.

## 8. R_ONLY не превращается в V

Даже 22+22 PASS не меняют39 старых открытий/OOS/пару отбора.
Не создаются canonical CEL, links,21 V-locks или пропуска.
Будущий V-stage — отдельный лист/review/authority: unchanged
native _proverit, canonical identity,21 committed locks ДО V read,
штатный guard и отказ при ошибке commit. Здесь его реализации нет.
