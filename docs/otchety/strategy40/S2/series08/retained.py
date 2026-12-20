"""Diagnostic overlap of the actual continuations, plus opportunity cost at fixed exposure."""
import csv
import json
import sys
import numpy as np
from k12dev import TEMP,attempt,write,sha,panel
from book import SCENARIOS,charge,price
from series06.retained import compare
from series04.economics import reconcile
from series05.runner import tails
from .runner import FOLDER


def read(key,sc):
    num=int(key[:-1])
    folder=FOLDER if num>=338 else FOLDER.parent/('series07' if num>=298 else 'series06')
    item,=[t for t in csv.DictReader((folder/'CONCENTRATION.csv').open()) if t['key']==key[:-1]+'A']
    run=item['run']
    row,=[r for r in map(json.loads,(folder/'journal.jsonl').open())
          if r['state']=='COMPLETE' and r['id']==run]
    file=TEMP/run/(sc+'.npz')
    assert sha(file)==row['output'][file.name]
    with np.load(file) as data:
        book=data[key[-1]]
    rows=book[book['q']>0]
    assert (rows['side']==1).all()
    return rows


def contrasts(p,x,y):
    left,right=[reconcile(v,p) for v in (x,y)]
    delta=left['net']-right['net']
    assert delta.sum()==x['net'].sum()-y['net'].sum()
    a,b=left['exp'].sum(),right['exp'].sum()
    now=left['net']*(min(a,b)/a)-right['net']*(min(a,b)/b)
    def split(net):
        return [round(t.sum()/100,2) for t in np.split(net,[p.split])]
    return dict(cash=split(delta),cut=tails(delta,p.split),scaled=split(now),fraction=min(a,b)/max(a,b))


def longer(p,x,ref,cfg):
    prior={(r['day'],r['j'],r['buy']):r for r in ref}
    extension={}
    for a in x:
        k=a['day'],a['j'],a['buy']
        r=prior.get(k)
        if r is not None and a['sell']>r['sell']:
            assert r['o']==a['o']
            q=int(min(r['q'],a['q']))
            def proceeds(v):
                raw,fee=charge(q,price(v['x'],-cfg.bp))
                return raw-fee
            paid=proceeds(a)-proceeds(r)
            extension[k]=(paid,a['net']-r['net']-paid,r['sell'],a['sell'],r['x'],a['x'],q)
    return extension


def study(p,sc):
    pairs=['338B 338T','338B 338U','338B 338A','338B 338X','343A 343X','343A 343W',
           '343C 343X','343C 343W','355B 355X','355B 355V','358C 358V','360C 338B','360C 360U',
           '375B 375U','376A 376T','376A 376X','376A 376H','376A 338A','376A 358A',
           '377A 377X','377A 376A','377B 375B','377C 377A']
    tests={'338A':'338T','338B':'338T','338C':'338T','343A':'343T','343C':'343T',
           '376A':'376H','377A':'377H','377C':'377J'}
    other=['332U 338B','338B 358V','375U 297A','377U 375U','377B 375W','376A 338B']
    keys=sorted(set(tests)|set(tests.values())|{v for t in pairs+other for v in t.split()})
    b={k:read(k,sc) for k in keys}
    report={k:contrasts(p,*(b[h] for h in k.split())) for k in pairs}
    report['matches']={k:compare(*(b[h] for h in k.split())) for k in other}
    ext={k:longer(p,b[k],b[v],SCENARIOS[sc]) for k,v in tests.items()}
    co=ext['338A']
    assert set(ext['343A']).isdisjoint(ext['343C'])
    assert set(ext['343A'])|set(ext['343C'])<=set(co)
    assert set(ext['338C'])==set(co) and set(co)<=set(ext['338B'])
    report['extensions']={}
    for k,data in ext.items():
        a=np.zeros((2,2,4),np.int64)
        for key,(cash,other,first,last,sale,end,q) in data.items():
            same=key in co and co[key][2:6]==(first,last,sale,end)
            a[int(key[0]>=p.split),int(same)]+=[1,cash,other,int(same and q==co[key][6])]
        report['extensions'][k]=a/[1,100,100,1]
    return report


if __name__=='__main__':
    files=['retained.py','runner.py','RESULTS.csv','../series06/retained.py','CONCENTRATION.csv',
           '../book.py','../series04/economics.py','../series05/runner.py','SERIES.csv','OPENING.json',
           'CARD338.md','CARD343.md','CARD376.md','CARD377.md']
    files+=['../series0'+v+'/'+f for v in '67' for f in ('CONCENTRATION.csv','RESULTS.csv','journal.jsonl')]
    with attempt(sys.argv[1],files,FOLDER) as output:
        p=panel()
        data={sc:study(p,sc) for sc in ('base','b7','late','joint','b12')}
        write(output/'RETAINED.json',data)
        print(data['base']['extensions'])
