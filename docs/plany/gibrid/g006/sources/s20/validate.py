"""Offline completeness assertions on source metadata only."""
import csv, json, hashlib, collections
from pathlib import Path
import tables

def rows(file):
    with open(file,encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

docs=rows('inventory.csv')
nn=rows('notices.csv')
pub=rows('publication.csv')
names=rows('names.csv')
r=tables.inputs()
assert [(x['period'],x['kind'],x['url']) for x in docs+nn]==list(tables.urls())
assert len(docs)==len(pub)==48 and len(nn)==4
assert [(x['period'],x['kind']) for x in docs]==[(x['period'],x['kind']) for x in pub]
assert all(x['admitted']=='no' for x in pub)
assert len({x['sha256'] for x in docs+nn if x['sha256']})==48
assert all(x['http']=='200' and len(x['sha256'])==64 for x in docs+nn if x['status']!='network_error')
assert all(x['status']=='notice' and x['notice_stamp'] for x in nn)
assert all(x['close'] and x['date'] for x in docs if x['status']=='pdf')
assert [(x['period'],x['kind']) for x in docs if x['status']!='pdf']==[(p,'SC') for p in ['Nov14','May15','Nov15','Nov19']]
for i,a in enumerate(r[:48]):
    st,persons=tables.russian(a)
    assert st==docs[i]['ru_status'] and st!='inspect'
    local=[q for q in names if q['period']==a['period'] and q['kind']==a['kind']]
    assert local==[{k:str(v) for k,v in x.items()} for x in persons]
for fname in ['scan.jsonl','second.jsonl','covers.jsonl']:
    print(fname,len(Path(fname).read_text().splitlines()))
for k,z in [('status',docs+nn),('ru_status',docs),('explicit_class',names),('coverage',pub)]:
    print(k,dict(collections.Counter(q[k] for q in z)))
print('PASS inventory consistency only')
