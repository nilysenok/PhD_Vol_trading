"""Section 09 only, reproducing the primary frozen metadata. No network."""
from datetime import time
from zoneinfo import ZoneInfo
import audit as a
p=a.Path('../../sources/s52a')
frozen=a.json.loads(a.Path('freeze.json').read_text())
assert frozen['program']==a.digest(a.Path('audit.py').read_bytes())
assert frozen['card']==a.digest(a.Path('../../sources/S52_A.md').read_bytes())
assert (p/'urls.txt').read_text().splitlines()==['https://'+a.HOST+d for d in frozen['paths']]
assert a.digest((p/'FROZEN.sha256').read_bytes())=='da17fc287af8080897545d90b58de6c83617685f27b6970900e68bfa508e7913'
expected={}
for name in ['FROZEN.sha256','PARTIAL.sha256']:
    for line in (p/name).read_text().splitlines():
        sha,k=line.split()
        expected[a.Path(k).name]=sha
def read(name):
    raw=(p/name).read_bytes()
    assert a.digest(raw)==expected[name]
    return raw
log=[a.json.loads(l) for l in read('log.jsonl').splitlines()]
assert [r['url'] for r in log]==(p/'urls.txt').read_text().splitlines()
assert log[0]['sha256']==expected['cdx09.json'] and log[0]['status']==200 and log[1]['status'] is None
raw=read('cdx09.json')
rows=a.validate(raw,'09')
print('fixed input',a.digest(raw),'rows',len(rows))
hits,first=a.usable(rows)
days={t.date() for t,k in hits}
tz=ZoneInfo('Europe/Moscow')
def morning(d):
    return a.datetime.combine(d+a.timedelta(days=2),time(9),tz)
seen={}
for d,t in sorted(hits):
    seen.setdefault(t,d.date())
mapped=[]
for s in a.annual('09',rows):
    y=s['year']
    mapped.append([s['section'],y,s['rows'],len({tuple(r) for r in a.json.loads(raw)[1:] if r[0][:4]==str(y)}),
        s['stamps'],s['days'],s['months'],s['other'],s['empty'],s['pdf_digest'],
        len({t for t,k in hits if t.year==y}),s['valid_days'],s['valid_months'],s['digests'],
        sum(d.year==y for d in seen.values()),s['new_days']])
daily=[['09',d.strftime('%Y%m%d'),morning(d).isoformat(),int(d in first)] for d in sorted(days)]
cuts=[]
for b in (2016,2018):
    for j in range((b-2015)*4+1):
        cut=a.datetime(2015+j//4,(j%4)*3+1,1,tzinfo=tz)
        cuts.append([b,cut.date().isoformat(),sum(morning(d)<cut for d in days),sum(morning(d)<cut for d in first)])
    print('cut, maximum possible first-digest overlap, SEP, attainable:',b,cuts[-1][-1],4*(b-2014),cuts[-1][-1]>4*(b-2014))
for key,tbl in [('cuts',cuts),('stats',mapped),('days',daily)]:
    with open('shared_'+key+'.csv','x') as out:
        a.csv.writer(out,lineterminator='\n').writerows(tbl)
    table=list(a.csv.reader(read('partial_'+key+'09.csv').decode().splitlines()))
    assert table[1:]==[list(map(str,row)) for row in tbl]
    print(key,len(tbl),len(table[0]),'exact')
