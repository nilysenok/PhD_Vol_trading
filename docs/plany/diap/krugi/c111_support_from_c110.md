# C111: structural support FAIL, metadata agreement PASS

Только sealed C110 metadata; новый111 ETL/teacher/fit/R/V=0.
Цены/Y/utility/W/A/метрики/ranks/predictions не читались.
Metadata inspection не financial RUN и не новая R-попытка.

## Наследование SOURCE/B0

FINAL111 §§3–4 прямо наследует FINAL110 §§3–6. Совпадают
native first-volume SOURCE, общие guards, X4 и whole B0 pool.
E/Q/R и COLD_NO_ENTRY не формируют teacher pool: он независим
от actual/model readiness. ID=B0|strategy|ticker|close_end ISO.
B0 entry/observed exit и label_end остаются прежними; новый W/A
меняет target, но не физическую opportunity. M3 не teacher.

M1/M2 внутри каждой роли полностью совпали на разрешённой
проекции SOURCE/paper metadata и count: это одна pool, не2клоны.
Между ролями physical ID/ticker/signal_time/label_end EXACT.
Closed-индикатор EXACT; raw nonclosed status имеет разные имена.
Строго проверены aliases: admission/div_ban/unexecuted→unexecuted,
right_mark→unfinished, closed→closed; прочие пары запрещены.
Первый author pass требовал raw status equality и остановился
до записи CSV; исправлена только эта диагностическая проверка.
Ни closed label, ни eligibility mask не подменялись.

Точные metadata counts — UPPER BOUND для C111: дополнительная
проверка новых W/A/defined labels может только уменьшить N либо
датьERROR, не добавить observations. Денежная валидность вне scope.
Source leaf6de012e8c9773755dd9a81f8d4964500f77bbf1d данROOT.
Обе provenance code maps покрыты root proof ce36d7e7…;
runtime HEAD не проверялся этим листом. Author financial selfverify
здесь не заменён и его результат не предполагается.

## Seals/проекция/порядок

Обе OUT имеют8 START/8 SUCCESS и финальный RUN_SUCCESS.
Completion prefix SHA/размер совпали; completion SHA связан с
RUN_SUCCESS;8 terminal SUCCESS. Выбранные manifests/parquet SHA
совпали с lifecycle/completion inventory. Partial не читалось.

Parquet projection строго:
- events:source_id,ticker,signal_time;
- samples:sample_id,ticker,signal_time,status,label_end;
- model_states:cutoff,n,status,selected_ids.
Whole-file SHA без декодирования остальных колонок.
Ни raw/positions, ни days/ledger/model_json не открывались.
JSON manifests/provenance структурно разобраны; financial subtrees
не access/emitted. Parquet денежные колонки не декодировались.

Unique physical ID; events IDs=samples IDs; максимум1/ticker/date.
Unfilled/rightmark/missing не превращены в closed0.
Сначала2014<=signal_time<cutoff, затем status=closed и label_end
конечен и строго<cutoff. Equality исключена; dedup не применяется.
Vector mask и отдельный scalar loop дали одинаковые56 count rows.
Jan N и selected IDs совпали с model metadata: 56 M1/M2 checks.
Fit/teacher/ETL для этого не запускались.

## Counts

independent

```text
year JanS5 JulS5 JanS6 JulS6
2015 60 125 66 132
2016 195 268 193 248
2017 350 399 333 388
2018 469 529 462 518
2019 583 658 579 652
2020 730 801 719 789
2021 875 945 852 910
```

author

```text
year JanS5 JulS5 JanS6 JulS6
2015 60 125 66 132
2016 195 268 193 248
2017 350 399 333 388
2018 469 529 462 518
2019 583 658 579 652
2020 730 801 719 789
2021 875 945 852 910
```

## Интерпретация

Оба2015cutoff<1000 обеих стратегий/ролей: True.
Independent agreement получен после freeze обоих собственных CSV.
Все56 ключей и N_upper/JanN/Janmatch совпали EXACT, max count delta0.
При чистой validation
JanCOLD и JulCOLD =>COLD_NO_ENTRY весь2015 у всех6 policies.
Полная cash книга имеет Sharpe0 по прежней формуле; обязательный
год>0 структурно невозможен. При validation ERROR запуск остановится;
VALID2015 model из этого pool всё равно не возникает.
Это следствие FINAL111 §8/10, не измеренная доходность/new R.
Порог1000, schedule, source, teacher, fallback и gates не менялись.
Phase2 не реализована, не запускалась, не проектировалась.

Структурный primaryFAIL доказан для этого неизменного pool/FINAL111:
VALID2015 невозможен при обоих cutoff. Это не остановка общей цели
владельца и не оценка новой alpha; лист не разрешает обход порога
или затратный R111 ради получения предопределённого нулевого года.

## Physical status пары

```text
S5 closed -> closed: 1008
S5 admission -> unexecuted: 514
S5 div_ban -> unexecuted: 4
S6 closed -> closed: 970
S6 admission -> unexecuted: 695
S6 div_ban -> unexecuted: 3
```

CSV:state/c111_support_counts.csv; SHA256:
4c5fbdef001595a269d7ce052a6134705ab8ce7f4846d6fda36ae3f4914117d3

## SHA исходных файлов

data/run/diap_c110_author_01/authorization.json
019c6c9a14f16e2ac7ae4233f59a2f14cb5b03f55efcea6cbafa271fc5db5002

data/run/diap_c110_author_01/bootstrap_SUCCESS.json
f6d9f2ce9aef99d351d2944728ed533642eb53df34a8460089088a3c3500e34a

data/run/diap_c110_author_01/selected/S5-1_7026165bfc484397800b2350677005af/manifest.json
8b1d4e10318c43a89e2f3ca1b09150a22c46cf3ba9b2514013157ddf81fb5dc3

data/run/diap_c110_author_01/selected/S5-1_7026165bfc484397800b2350677005af/primary/events.parquet
d4e5ac083d365e5770eaa705e47344bedc455c3cd0f0663237fc81e250ccc180

data/run/diap_c110_author_01/selected/S5-1_7026165bfc484397800b2350677005af/primary/model_states.parquet
866f24fdb633cc16d5cdaa53573ce131d106d4e4e0aaa6dbfc0b0a22fc80324e

data/run/diap_c110_author_01/selected/S5-1_7026165bfc484397800b2350677005af/primary/samples.parquet
e997413fe905db7ce466075ed94dcf72e233c8a3fbe708741357e1c5e7c540b7

data/run/diap_c110_author_01/selected/S5-2_2c6bdebef7754f988ec1123f3511cd04/manifest.json
506c954b922c1c617cc9f9c57f043ae73ec6d8ca05f143b5691bbff46e20db83

data/run/diap_c110_author_01/selected/S5-2_2c6bdebef7754f988ec1123f3511cd04/primary/events.parquet
d4e5ac083d365e5770eaa705e47344bedc455c3cd0f0663237fc81e250ccc180

data/run/diap_c110_author_01/selected/S5-2_2c6bdebef7754f988ec1123f3511cd04/primary/model_states.parquet
50c1b8e19c2e0890af7d9ab971232e2f684954283619b971cc6f94b8654721e8

data/run/diap_c110_author_01/selected/S5-2_2c6bdebef7754f988ec1123f3511cd04/primary/samples.parquet
e997413fe905db7ce466075ed94dcf72e233c8a3fbe708741357e1c5e7c540b7

data/run/diap_c110_author_01/selected/S6-1_537b6cd0d85d445f9676fe242a4c3e70/manifest.json
f226dc407c1310033097b7b961b840bf759a65c786dc968ed0f17dc8415b35a2

data/run/diap_c110_author_01/selected/S6-1_537b6cd0d85d445f9676fe242a4c3e70/primary/events.parquet
a3a7878fae31ffd52c82bc27c118771006c14db693c9b9a83894fcb3c2f88aa3

data/run/diap_c110_author_01/selected/S6-1_537b6cd0d85d445f9676fe242a4c3e70/primary/model_states.parquet
2a56d19e075e52403f8997d1aeaf16f976f2f5c278ae735802ef4080a59f2893

data/run/diap_c110_author_01/selected/S6-1_537b6cd0d85d445f9676fe242a4c3e70/primary/samples.parquet
f2137e1ebc80d2a39a530e5f383cc6f341964a4941ccdc9406fcc29849daa4a0

data/run/diap_c110_author_01/selected/S6-2_5cbd92d76e1f4d5783643c406b6a5d68/manifest.json
6669b7fd705199f4019128bb1c918e13bfcf36b8696fac66f07b0600e42a4fc8

data/run/diap_c110_author_01/selected/S6-2_5cbd92d76e1f4d5783643c406b6a5d68/primary/events.parquet
a3a7878fae31ffd52c82bc27c118771006c14db693c9b9a83894fcb3c2f88aa3

data/run/diap_c110_author_01/selected/S6-2_5cbd92d76e1f4d5783643c406b6a5d68/primary/model_states.parquet
faa12b5880f8397d00c7a55309a5f42c49991741d898f98eee3f34e8d3dc2139

data/run/diap_c110_author_01/selected/S6-2_5cbd92d76e1f4d5783643c406b6a5d68/primary/samples.parquet
f2137e1ebc80d2a39a530e5f383cc6f341964a4941ccdc9406fcc29849daa4a0

data/run/diap_c110_author_01/selected/completion.json
56685574e01c282296a7db414d9898e1ea4f5dec43e8c8969e3b7b0639a05853

data/run/diap_c110_author_01/selected/lifecycle.jsonl
802c474695abe9118e2c52dcf0d9a7e39a9c702a03680babd577e7f6f91f6826

data/run/diap_c110_author_01/selected/provenance.json
576644c4d2636f51666273e3709e36726e1e1c601ae690e9a687b6d1de43b304

data/run/diap_c110_independent_01/authorization.json
019c6c9a14f16e2ac7ae4233f59a2f14cb5b03f55efcea6cbafa271fc5db5002

data/run/diap_c110_independent_01/bootstrap_SUCCESS.json
f6d9f2ce9aef99d351d2944728ed533642eb53df34a8460089088a3c3500e34a

data/run/diap_c110_independent_01/selected/S5-1_6cf241d1a82f40bd92e8f09c4a873e68/manifest.json
7b8f6a4299020605ded8c4280932b47a31707c8cfcc36cf024cbf5ab416f3a26

data/run/diap_c110_independent_01/selected/S5-1_6cf241d1a82f40bd92e8f09c4a873e68/primary/events.parquet
dd8472729396d304bca6e631104861efea04f267c2e960f5f32bcfb403c0b0b9

data/run/diap_c110_independent_01/selected/S5-1_6cf241d1a82f40bd92e8f09c4a873e68/primary/model_states.parquet
db91f178fd680790bbe28d0578a2ded082c163538cc28cd0ecc1b3f26d9d458d

data/run/diap_c110_independent_01/selected/S5-1_6cf241d1a82f40bd92e8f09c4a873e68/primary/samples.parquet
700931c2fe64e79b31e0121af198bceac605b2a1a41926f950520228604bfba8

data/run/diap_c110_independent_01/selected/S5-2_4d5798416a3245d0aa237ef88d3c79b3/manifest.json
97c5168a32f9cdc785fa89e0c8539c3a3ca975a203e233241e360bdbd91bbecd

data/run/diap_c110_independent_01/selected/S5-2_4d5798416a3245d0aa237ef88d3c79b3/primary/events.parquet
dd8472729396d304bca6e631104861efea04f267c2e960f5f32bcfb403c0b0b9

data/run/diap_c110_independent_01/selected/S5-2_4d5798416a3245d0aa237ef88d3c79b3/primary/model_states.parquet
4f70b6080c7abf40baf8e56e2a21c770b4882abd6df22c4b44d2df45fb84aaa8

data/run/diap_c110_independent_01/selected/S5-2_4d5798416a3245d0aa237ef88d3c79b3/primary/samples.parquet
700931c2fe64e79b31e0121af198bceac605b2a1a41926f950520228604bfba8

data/run/diap_c110_independent_01/selected/S6-1_ef470e35e36646c7b6349fa1e70f7261/manifest.json
cfc36a1abb2a5bb245cf4d9f09e22db46b42ac7080f5bde4b9fceb6e161bf1c4

data/run/diap_c110_independent_01/selected/S6-1_ef470e35e36646c7b6349fa1e70f7261/primary/events.parquet
56ba39d5c4a3f9e053f70b56f62e4177cee7b4f16ac95d5fcb6fcf38cc4a5bcd

data/run/diap_c110_independent_01/selected/S6-1_ef470e35e36646c7b6349fa1e70f7261/primary/model_states.parquet
f599ceefb686e1f61f49560e041562ec62dd807c9b20193e9320d961c82ab74e

data/run/diap_c110_independent_01/selected/S6-1_ef470e35e36646c7b6349fa1e70f7261/primary/samples.parquet
d4bb0988beda41c292991b01046e62065a46ca66736fdab46f282de68b512174

data/run/diap_c110_independent_01/selected/S6-2_2df73f987ae44fc7bbae3250b2d0a03f/manifest.json
ce2073285cbc2fdf6adda44530306ecca95ee06b9f0603d001aaf74065922d0e

data/run/diap_c110_independent_01/selected/S6-2_2df73f987ae44fc7bbae3250b2d0a03f/primary/events.parquet
56ba39d5c4a3f9e053f70b56f62e4177cee7b4f16ac95d5fcb6fcf38cc4a5bcd

data/run/diap_c110_independent_01/selected/S6-2_2df73f987ae44fc7bbae3250b2d0a03f/primary/model_states.parquet
1223ff14ecfec9ac2b69d4071abc58a839dcf5cd5465ce8e2496cc8bec7c3e59

data/run/diap_c110_independent_01/selected/S6-2_2df73f987ae44fc7bbae3250b2d0a03f/primary/samples.parquet
d4bb0988beda41c292991b01046e62065a46ca66736fdab46f282de68b512174

data/run/diap_c110_independent_01/selected/completion.json
e065f0331a5a43602db51cdbcf4386a40b218f72608e867d2ea8433ca6a1ebbb

data/run/diap_c110_independent_01/selected/lifecycle.jsonl
85a50ad24c49f0914187594ef4a55993105e667a1be39f6021047cc6c494555c

data/run/diap_c110_independent_01/selected/provenance.json
5de26b4010ad2ea7cd025752512d4b784fc6bea46ace259dd70a56dfe5a9d89d

docs/plany/diap/state/c110_parent_full_proof.json
ce36d7e7e73687b4be145e547185644cdd6f568cd4697babcfc224b47319a178

## Independent agreement и состояние

Independent сначала самостоятельно создал свой56-row CSV; author
сначала самостоятельно создал свой. До этого чужие numbers/CSV не
читались. После двух завершённых результатов выполнена сверка:
56/56 (role,strategy,cutoff), N_upper, JanN и Janmatch EXACT.
Peer CSV:state/c111_support_independent_counts.csv; SHA256:
076c1d8388db968f6f5416688d2d899c0079e36a040880d740ed06048daec214
Author CSV выше не изменялся после сверки.
Peer отдельно подтвердил свой comparison тем же результатом.
Разница CSV schema: peer дополнительно хранит year/cutoff_kind;
они сверены с cutoff. ISO date и midnight timestamp нормализованы
только как даты. Ни один count/financial field не отбрасывался.

G1–G4 author checks выполнены:4/4.
Четыре прохода: контракт; IDs/purge; два counts+Jan ID match;
scope/SHA/интерпретация; затем независимое agreement.
Таблицы и CSV rows<=60. Реальные111 financial attempts не добавлялись.

## Минимальный ROOT повтор count (только metadata)

Команда не читает цены/targets и ничего не пишет. Полные исходные
SHA и seal-проверки приведены выше; этот повтор проверяет CSV
непосредственно по разрешённой проекции teacher/model metadata.

```python
import csv, json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
base = Path('docs/plany/diap')
with (base/'state/c111_support_counts.csv').open() as f:
    published = {
        (r['role'], r['strategy'], pd.Timestamp(r['cutoff'])):
        int(r['N_upper']) for r in csv.DictReader(f)
    }
checked = 0
for role in ('independent', 'author'):
    root = Path('data/run/diap_c110_'+role+'_01/selected')
    life = [json.loads(s) for s in
            (root/'lifecycle.jsonl').read_text().splitlines()]
    assert life[-1]['status'] == 'RUN_SUCCESS'
    done = {r['name']: r for r in life
            if r['status'] == 'SUCCESS'}
    assert len(done) == 8
    for strategy in ('S5', 'S6'):
        m = json.loads((root/done[strategy+'-1']['manifest'])
                       .read_text())
        a = m['views']['primary']['artifacts']
        p = pq.read_table(root/a['samples']['path'], columns=[
            'sample_id','ticker','signal_time','status',
            'label_end']).to_pandas()
        fit = pq.read_table(root/a['model_states']['path'],
            columns=['cutoff','n','selected_ids']).to_pandas()
        assert p.sample_id.is_unique
        for year in range(2015, 2022):
            for month in (1, 7):
                t = pd.Timestamp(year, month, 1)
                s = p[(p.signal_time >= '2014-01-01') &
                      (p.signal_time < t)]
                e = s[s.status.eq('closed') &
                      s.label_end.notna() & (s.label_end < t)]
                e = e.sort_values([
                    'signal_time','ticker','sample_id'])
                assert len(e) == published[(role,strategy,t)]
                if month == 1:
                    row = fit[fit.cutoff.eq(t)].iloc[0]
                    assert row.n == len(e)
                    assert json.loads(row.selected_ids) == \
                           e.sample_id.tolist()
                checked += 1
assert checked == 56
print('PASS56 metadata counts; Jan N/IDs exact')
```
