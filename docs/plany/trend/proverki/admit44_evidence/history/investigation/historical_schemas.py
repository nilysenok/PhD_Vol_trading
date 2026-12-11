"""Neutral cap122 metadata + parquet schema only, never read_table/values."""
import csv,json
from pathlib import Path
import pyarrow.parquet as pq
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
roots=[Path('/tmp/trend38_restored_development'),ROOT/'docs/plany/trend/cel',
       ROOT/'docs/plany/trend/cel/otkr_razrabotka',Path('/tmp/trend38_run/docs/plany/trend/cel')]
with (ROOT/'docs/plany/trend/cel/vorota.csv').open() as f:
    metadata=[(int(r['num']),r['s4']) for r in csv.DictReader(f)]
assert [n for n,_ in metadata]==list(range(1,123))
seen=set();rows=[]
for num,name in metadata:
    if name in seen:continue
    seen.add(name)
    p=next((x/name/'daily.parquet' for x in roots if (x/name/'daily.parquet').exists()),None)
    if p is None:raise FileNotFoundError(name)
    schema=pq.read_schema(p);cols=schema.names
    rows.append({'opening_first':num,'name':name,'path':str(p),'columns':cols,
                 'types':{f.name:str(f.type) for f in schema},
                 'missing_U6':sorted({'date','ticker','pos','g_close','cost'}-set(cols)),
                 'missing_current44':sorted({'date','ticker','pos','g_close','g_next','cost','entries','scale'}-set(cols))})
out={'scope':'schema-only101developmentfiles; no values/rawmarket/U6/model','files':rows,
     'count':len(rows),'all_U6_schema_valid':all(not r['missing_U6'] for r in rows),
     'schema_variants':sorted(set(tuple(r['columns']) for r in rows))}
with Path('/tmp/trend44_admit/investigation/historical_schema_result.json').open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({'count':len(rows),'all_U6_schema_valid':out['all_U6_schema_valid'],
                  'first_current_incompatible':next((r for r in rows if r['missing_current44']),None),
                  'schema_variants':out['schema_variants']},ensure_ascii=False,indent=2))
