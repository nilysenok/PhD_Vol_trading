"""Offline comparison of own A and B only after both freezes."""
import csv,json,sys
from source import available,digest,Path,sources
from geometry import count
prefix='retry/' if sys.argv[1:]==['retry'] else ''
old=Path('../s51a')
new=Path(prefix)
for f in [old/'FROZEN_2.sha256',Path('FROZEN_1.sha256')]+([Path('FROZEN_2.sha256')] if prefix else []):
    for line in f.read_text().splitlines():
        key,p=line.split()
        assert digest((f.parent/p).read_bytes())==key

def records(paths):
    data={}
    for p in paths:
        for day,status,info in map(json.loads,p.open()):
            if status=='resolved':
                assert day not in data
                data[day]=info
    return data


def levels(path):
    ans={}
    for r in csv.DictReader((path/'levels.csv').open()):
        k=tuple(r[t] for t in ('release','capture','availability_utc','year','rate8'))
        assert k not in ans
        ans[k]=int(r['count'])
    return ans


a=records([old/'events.jsonl',old/'events_repeat.jsonl'])
b=records([Path('events.jsonl')]+([Path('events_repeat.jsonl')] if prefix else []))
la,lb=levels(old),levels(new)
with open('COMPARE.csv','x') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['release','year','old','new','same_rows','new_below','status'])
    for d,c,u,sha in sources():
        if d not in b:
            w.writerow([d,'','','','','','unresolved'])
            continue
        row=b[d]
        assert row['capture']==c and row['url']==u and row['sha']==sha
        assert row['centres']==a[d]['centres'] and row['base']==a[d]['base'] and row['scale']==a[d]['scale']
        assert sorted(a[d]['glyphs']+row['below_zero'])==row['glyphs']
        old_keys={k for k in la if k[0]==d}
        new_keys={k for k in lb if k[0]==d}
        assert all(k[1]==c and k[2]==available(c) for k in old_keys|new_keys)
        assert all(lb[k]==la[k] for k in old_keys)
        extra=new_keys-old_keys
        assert all(int(k[4])<0 for k in extra)
        assert sum(lb[k] for k in extra)==len(row['below_zero'])
        for idx in (0,1):
            yr=int(d[:4])+idx
            same=sum(int(k[3])==yr for k in old_keys)
            delta=sum(lb[k] for k in extra if int(k[3])==yr)
            w.writerow([d,yr,a[d]['totals'][idx],row['totals'][idx],same,delta,
                        'signed' if delta else 'same'])
            assert a[d]['totals'][idx]+delta==row['totals'][idx]
        if extra:
            print(d,sorted(extra),row['below_zero'])
            print('zero, scale, negative ticks, label top',
                  row['base'],row['scale'],row['ticks_below_zero'],row['lower_limit'])
            print('year centres, gap',row['centres'],row['gap'])
print('matched releases',len(b),'A rows',len(la),'B rows',len(lb))
