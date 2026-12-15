"""No imports from pilot, no network. Run on a locally finished or growing log."""
import hashlib
from pathlib import Path
import calendar
import datetime as dt
import zlib
import json
from collections import Counter

def sha(b):
    return hashlib.sha256(b).hexdigest()

base=Path(__file__).parent
f=json.loads((base/'freeze.json').read_text())
for path,pin in f['sha256'].items():
    assert sha((base/path).read_bytes())==pin

omit={'01-01','01-19','02-16','05-25','07-03','09-07','10-12','11-11','11-26','12-25'}
all_days=[]
plan=[]
n=0
for month in range(1,13):
    for w in calendar.monthcalendar(2015,month):
        for d in w[:5]:
            if not d:
                continue
            mmdd=f'{month:02d}-{d:02d}'
            key='2015-'+mmdd
            if mmdd not in omit:
                n+=1
                plan.extend([key+'\tM\thttps://www.govinfo.gov/metadata/pkg/FR-'+key+'/mods.xml',
                             key+'\tF\thttps://www.govinfo.gov/content/pkg/FR-'+key+'/html/FR-'+key+'-FrontMatter.htm'])
            all_days.append(key+'\t'+('excluded_hypothesis' if mmdd in omit else str(n)))
assert all_days==(base/'calendar.tsv').read_text().splitlines()
assert n==251 and len(plan)==502 and plan==(base/'plan.tsv').read_text().splitlines()
j=[json.loads(line) for line in (base/'network.jsonl').read_text().splitlines()]
r=[e for e in j if e['step']=='request']
h=[e for e in j if e['step']=='headers']
b=[e for e in j if e['step']=='response']
t=[e for e in j if e['step']=='check']
for entries in [r,h,b]:
    assert [e['i'] for e in entries]==list(range(len(entries)))
assert f['at']<r[0]['timeUTC']
assert len(r)<=502 and len(b)<=len(h)<=len(r)
gaps=[(dt.datetime.fromisoformat(i['timeUTC'])-dt.datetime.fromisoformat(p['timeUTC'])).total_seconds() for i,p in zip(r[1:],b)]
assert all(g>=2 for g in gaps)
classes=Counter()
records=Counter()
review=Counter()
months=Counter()
flags=Counter()
pages=[]
doubles=[]
ids={}
for i,entry in enumerate(t):
    day=entry['date']
    assert plan[2*i].split('\t')[0]==day
    content=(base/(day+'.json.z')).read_bytes()
    assert sha(content)==entry['sha']
    obj=json.loads(zlib.decompress(content))
    meta=obj['meta']
    assert entry['rows']==len(obj['rows'])
    assert entry['exceptions']==len(obj['problems'])
    flags.update(x[0] for x in obj['problems'])
    months[day[:7]]+=1
    if meta.get('issue')!=i+1 or meta.get('vol')!=80:
        records['wrong or absent issue']+=1
    if meta.get('start') and meta.get('end'):
        if pages:
            records['inter_issue_'+str(int(meta['start'])-pages[-1][1]-1)]+=1
        pages.append((int(meta['start']),int(meta['end'])))
    for row in obj['rows']:
        access=row[0]
        if access in ids:
            doubles.append((access,ids[access],day))
        ids.setdefault(access,day)
        classes[row[1]]+=1
        review.update(x[0] for x in row[-2])
print('All pins, date plan, request order, observed gaps and saved SHA PASS')
print('requests, headers, responses, checked, unrequested:',len(r),len(h),len(b),len(t),502-len(r))
print('status',dict(Counter(e['status'] for e in h)), 'min gap',min(gaps,default=None))
print('months_checked',dict(months))
print('classes',dict(classes))
print('duplicate ids',len(doubles),doubles[:5])
print('records',dict(records))
print('exceptions',dict(flags))
print('flags',dict(review))
print('last checked',t[-1] if t else None)
print('last log record',j[-1])
