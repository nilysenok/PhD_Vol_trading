"""Archived positions and the cost of the final four nights of 332."""
import csv
import json
import sys
import numpy as np
from k12dev import TEMP,attempt,write,sha,panel
from market import index
from series06.retained import compare
from series04.economics import reconcile
from series05.runner import tails
from .runner import FOLDER


def read(key,sc):
    folder=FOLDER if int(key[:-1])>=298 else FOLDER.parent/'series06'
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
    assert 'trim_q' not in rows.dtype.names
    return rows


def holding(p,u,t):
    for name in ('day','j','q','debit','nday','buy','o'):
        assert np.array_equal(u[name],t[name])
    assert (u['sell']//54==8).all() and (t['sell']//54==4).all()
    out={}
    for name,keep in [('none',t['nday']==-1),('observed',t['nday']>=0)]:
        x,y=u[keep],t[keep]
        first=x['day']<p.split
        def split(values):
            return [round(values[q].sum()/100,2) for q in (first,~first)]
        def movement(r):
            d=p.first+r['day']
            initial=p.market[d,r['buy'],0]
            end=p.market[d+r['sell']//54,r['sell']%54,0]
            return r['debit']*(end-initial)/initial
        net=x['net']-y['net']
        residual=net-movement(x)+movement(y)
        fund=np.array([r['debit']*p.rf[int(r['day'])+5:int(r['day'])+9].sum() for r in x])
        cash=reconcile(x,p)['net']-reconcile(y,p)['net']
        assert cash.sum()==net.sum()
        clean=~(x['over_in']|x['over_out']|y['over_out'])
        out[name]=dict(count=[first.sum(),(~first).sum()],net=split(net),fund=split(fund),
                       financed=split(net-fund),clean=split(net*clean),normal=clean.sum(),
                       index_missing=(~np.isfinite(residual)).sum(),market=split(np.nan_to_num(residual)),
                       delta_cut=tails(cash,p.split))
    return out


def study(p,sc):
    pairs=['304C 298T','309C 298T','321C 298T','329Y 316X','329C 316X','332A 298T',
           '333B 297A','333C 297A','336A 298T','336A 335U','336A 336T','337A 297A',
           '337A 335U','337B 298T','337C 336T','337C 337B','337A 337W']
    keys={k for name in pairs for k in name.split()}|{'332T','332U'}
    books={k:read(k,sc) for k in sorted(keys)}
    result={name:compare(*(books[k] for k in name.split())) for name in pairs}
    result['holding']=holding(p,books['332U'],books['332T'])
    return result


if __name__=='__main__':
    files=['retained.py','runner.py','RESULTS.csv','../series06/retained.py','../series06/RESULTS.csv',
           '../series06/journal.jsonl','../series06/CONCENTRATION.csv','CONCENTRATION.csv','../book.py',
           '../market.py','../series04/economics.py','../series05/runner.py','CARD332.md','SERIES.csv','RESERVES329.json','CARD329.md']
    with attempt(sys.argv[1],files,FOLDER) as output:
        p=panel()
        index(p)
        data={sc:study(p,sc) for sc in ('base','b7','late','joint','b12')}
        write(output/'RETAINED.json',data)
        print(data['base'])
