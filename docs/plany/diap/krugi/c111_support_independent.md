# C111 — independent engineering support gate, metadata only

Собственный CSV завершён ДО чтения author count:
state/c111_support_independent_counts.csv,56 строк,
SHA256076c1d8388db968f6f5416688d2d899c0079e36a040880d740ed06048daec214.
Сверка с отдельным author подсчётом завершена ТОЛЬКО после собственного
CSV freeze:56/56 counts и28/28JanN совпали EXACT. Author CSV
state/c111_support_counts.csv SHA256
4c5fbdef001595a269d7ce052a6134705ab8ce7f4846d6fda36ae3f4914117d3.
Оба CSV остались неизменными. Совместный structural primaryFAIL подтверждён.

В обеих sealed ролях C110 найден один и тот же upper support:

год      S5 Jan  S5 Jul  S6 Jan  S6 Jul
2015         60     125      66     132
2016        195     268     193     248
2017        350     399     333     388
2018        469     529     462     518
2019        583     658     579     652
2020        730     801     719     789
2021        875     945     852     910

Все2015 Jan/Jul значения<1000 у обеих стратегий/ролей. При valid
selected data FINAL111 допускает только COLD_NO_ENTRY, ни один из
двух fixed cutoff не даёт VALID. Fresh actual2015/2014flat исключает
inherited позицию: полный2015 cash, excess/Sharpe0 по контракту.
Это structural primaryFAIL, НЕ измеренный C111 PnL/новый R RUN.
Если дополнительная defined-validation обнаружит bad data, это
ERROR вместо COLD; VALID от этого не появится, rescue не разрешён.
Во всех остальных показанных cutoffs bound тоже<1000; для отказа
достаточно первого года. Phase2/новые кандидаты ради обхода не запускать.

## 1. Scope и sealed identities

Лист C111_SUPPORT_GATE_FROM_C110_20261211.md@21203fdbf.
ROOT предоставил qualified source leaf
6de012e8c9773755dd9a81f8d4964500f77bbf1d; source не читался/не менялся.
Authorization обоих OUT содержит один root proofSHA:
ce36d7e7e73687b4be145e547185644cdd6f568cd4697babcfc224b47319a178.
Обе provenance связывают FINAL110 SHA
7e361f3e098c88d8b1951dc5d31760f44342388eb00f40f9fa4377e269eb1111.

OUT roots: data/run/diap_c110_independent_01 и
data/run/diap_c110_author_01; все входы ниже внутри selected/.
Проверены8SUCCESS,1RUN_SUCCESS,completion, no ERROR/INTERRUPTED,
8terminalSUCCESS attempts; SHA result/completion, lifecycle prefix,
SUCCESS manifest SHA и sample/model artifact SHA против completion.
Это narrow seal/input check; полный monetary selfverify не вызывался.
Его qualification предоставлена root, не изображается нашим пересчётом.

Independent seals:
lifecycle85a50ad24c49f0914187594ef4a55993105e667a1be39f6021047cc6c494555c
completione065f0331a5a43602db51cdbcf4386a40b218f72608e867d2ea8433ca6a1ebbb
result3919a25c355f58f488b93930839f839e0c765796da208be1dcb7104e3e5f02c9
provenance5de26b4010ad2ea7cd025752512d4b784fc6bea46ace259dd70a56dfe5a9d89d.
Author seals:
lifecycle802c474695abe9118e2c52dcf0d9a7e39a9c702a03680babd577e7f6f91f6826
completion56685574e01c282296a7db414d9898e1ea4f5dec43e8c8969e3b7b0639a05853
result3c248fcbd2b6c875d146c5d96d1b63fa1c24cbf8c8c6603254d3140996adcb55
provenance576644c4d2636f51666273e3709e36726e1e1c601ae690e9a687b6d1de43b304.

## 2. Только разрешённые projections

samples.parquet decoded columns EXACT:
source_id,sample_id,strategy,ticker,signal_time,status,label_end.
model_states.parquet decoded columns EXACT:year,cutoff,n,status.
events.parquet decoded columns EXACT:source_id,ticker,signal_time
только для проверки bijection source→teacher IDs, без цен/прогнозов.
PyArrow read_table(columns=...) не декодировал другие Parquet columns.
OHLCV/Y/U/nominal/RF/model_json/predictions/ranks/daybook не читались.
Были прочитаны имена/типы schema, не значения price/target columns.
JSON manifest/provenance распарсены структурно для identity/artifact
refs. Их financial subtrees не использовались/не выводились; буквальное
«никакого JSON-decode monetary subtree в RAM» не заявляется.
Result bytes только SHA; monetary values не извлекались.

Полные paths определяются SUCCESS[name=S5-2/S6-2].manifest и
views.primary.artifacts.samples/model_states; фиксированные папки:
ownS5=S5-2_4d5798416a3245d0aa237ef88d3c79b3/primary/;
ownS6=S6-2_2df73f987ae44fc7bbae3250b2d0a03f/primary/;
authorS5=S5-2_2c6bdebef7754f988ec1123f3511cd04/primary/;
authorS6=S6-2_5cbd92d76e1f4d5783643c406b6a5d68/primary/.

samples SHA, M1/M2 внутри каждой role/strategy ИДЕНТИЧНЫ:
ownS5 700931c2fe64e79b31e0121af198bceac605b2a1a41926f950520228604bfba8
ownS6 d4bb0988beda41c292991b01046e62065a46ca66736fdab46f282de68b512174
authorS5 e997413fe905db7ce466075ed94dcf72e233c8a3fbe708741357e1c5e7c540b7
authorS6 f2137e1ebc80d2a39a530e5f383cc6f341964a4941ccdc9406fcc29849daa4a0.
model_states SHA:
ownS5 4f70b6080c7abf40baf8e56e2a21c770b4882abd6df22c4b44d2df45fb84aaa8
ownS6 1223ff14ecfec9ac2b69d4071abc58a839dcf5cd5465ce8e2496cc8bec7c3e59
authorS5 50c1b8e19c2e0890af7d9ab971232e2f684954283619b971cc6f94b8654721e8
authorS6 faa12b5880f8397d00c7a55309a5f42c49991741d898f98eee3f34e8d3dc2139.
events SHA (та же primary папка M2):
ownS5 dd8472729396d304bca6e631104861efea04f267c2e960f5f32bcfb403c0b0b9
ownS6 56ba39d5c4a3f9e053f70b56f62e4177cee7b4f16ac95d5fcb6fcf38cc4a5bcd
authorS5 d4e5ac083d365e5770eaa705e47344bedc455c3cd0f0663237fc81e250ccc180
authorS6 a3a7878fae31ffd52c82bc27c118771006c14db693c9b9a83894fcb3c2f88aa3.

## 3. Почему это нужный upper pool, а не перенос названия

FINAL111§§3–5 наследует неизменные SOURCE/B0/X4/wholepaper110§§3–6.
Native first-ready volume-qualified source погашается до current/model
guards. Paper pool не зависит от actual покупки/COLD fallback/forecast.
C111 меняет objective, добавляет W/A и schedule109, но не source,
entry/common/div guards, fixed B0 exit или whole label endpoint.
Новый objective/actual prefix не создаёт физически новых papers.
Дополнительная validation Y/W/A может лишь уменьшить этот bound
или дать ERROR, не поднять support до1000.

Для каждой role проверено: M1/M2 source opportunities имеют одинаковые
physical keys; closed physical(ticker,signal_time,label_end) совпали.
source_id и sample_id unique; physical(ticker,signal_time) unique,
first-per-day(ticker,signaldate) unique. Между ролями весь разрешённый
closed projection, включая source_id/sample_id, совпал EXACT.
В каждой из4role/strategy пар source events и samples имеют
EXACT bijection(source_id,ticker,signal_time); пропущенных источников
или искусственного размножения labels относительно events не найдено.
Source namespace не принят за доказательство сам по себе.
Teacher status aliases различаются лишь вне closed: author unexecuted,
own admission/div_ban; они ВСЕ исключены, не zero labels.

Cutoff predicate order: signal>=2014 и signal<CUTOFF сначала;
затем status=closed,label_end notnull,label_end<CUTOFF. Closed endpoints
midnight и label_end>signal проверены; unknown/unfilled/rightmark не fit.
Никакого target-sign/actual-trade filter; unique physical count является
консервативной верхней границей для C111 eligible defined whole pool.
Все28Jan counts совпали с существующими model_states.n; сохранённые
states COLD_TRAIN, без вызова модели/нового fit. July — только новый
metadata cutoff на прежних immutable rows, не обучение C111.

## 4. Воспроизведение только counts, без перезаписи CSV

Из корня worktree; команда читает только те же projections. Seal/SHA
checks перечислены выше; parent может повторить их без financial verifier.

```sh
python3 - <<'PY'
import csv,json,hashlib
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
found={}
cols=['source_id','sample_id','strategy','ticker','signal_time','status','label_end']
for role in ('independent','author'):
 root=Path('data/run/diap_c110_'+role+'_01/selected')
 events=[json.loads(s) for s in (root/'lifecycle.jsonl').read_text().splitlines()]
 assert sum(e['status']=='SUCCESS' for e in events)==8
 assert sum(e['status']=='RUN_SUCCESS' for e in events)==1
 for strategy in ('S5','S6'):
  event=next(e for e in events if e['status']=='SUCCESS' and e['name']==strategy+'-2')
  mpath=root/event['manifest']
  assert hashlib.sha256(mpath.read_bytes()).hexdigest()==event['manifest_sha256']
  refs=json.loads(mpath.read_text())['views']['primary']['artifacts']
  for key in ('samples','model_states'):
   assert hashlib.sha256((root/refs[key]['path']).read_bytes()).hexdigest()==refs[key]['sha256']
  frame=pq.read_table(root/refs['samples']['path'],columns=cols).to_pandas()
  models=pq.read_table(root/refs['model_states']['path'],columns=['year','cutoff','n','status']).to_pandas()
  assert not frame.duplicated(['ticker','signal_time']).any()
  for year in range(2015,2022):
   for month in (1,7):
    cutoff=pd.Timestamp(year,month,1)
    available=frame.loc[(frame.signal_time>=pd.Timestamp('2014-01-01'))&(frame.signal_time<cutoff)]
    closed=available.loc[available.status.eq('closed')&available.label_end.notna()&(available.label_end<cutoff)]
    n=len(closed.drop_duplicates(['ticker','signal_time']))
    if month==1:assert n==int(models.loc[models.cutoff.eq(cutoff),'n'].iloc[0])
    found[role,strategy,str(year),cutoff.isoformat()]=n
with Path('docs/plany/diap/state/c111_support_independent_counts.csv').open() as f:
 stored=list(csv.DictReader(f))
assert len(found)==len(stored)==56
for r in stored:
 assert found[r['role'],r['strategy'],r['year'],r['cutoff']]==int(r['eligible_closed_physical_upper'])
print('PASS56 metadata counts; Jan28match; no fit/R; CSV not modified')
PY
```

## 5. Четыре прохода и состояние

1. Sealed8/14 metadata/lifecycle/provenance identities и разрешённые schema.
2. Expert contract comparison111→110 SOURCE/B0 и physical-ID proof.
3. Counterexamples: cold actual!=paper pool; IDs-клоны/дневная quota,
   future signal first, strict equal cutoff, nonclosed не zero label,
   additional validation не увеличивает N, baddefined=>ERROR не rescue.
4. Повторный metadata check bounded timestamps/closed projections:
   обе роли exact same closed metadata/IDs; Jan28fitNmatch.
Author count не прочитан до собственного CSV freeze. External agreement
56/56exact иJan28/28match; воспроизводимая команда§4 личноPASSexit0,
CSV не изменён. Закрыто6/6 independent support gates.
Новых financial teacher/fit/ETL/R/V не запускалось; source/card/пороги/
старые sealed outputs/phase1 files не менялись этим support листом.
