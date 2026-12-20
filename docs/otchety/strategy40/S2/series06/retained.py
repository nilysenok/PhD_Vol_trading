"""Reconcile repeated positions and overlapping risk in the finished studies only."""
from pathlib import Path
import json
import sys
import numpy as np
from k12dev import TEMP,attempt,write,sha
from .runner import FOLDER


def read(key,sc):
    folder=FOLDER if int(key[:-1])>=258 else FOLDER.parent/'series05'
    run='r'+key[:-1]+'a'
    row,=[r for r in map(json.loads,(folder/'journal.jsonl').open())
          if r['state']=='COMPLETE' and r['id']==run]
    file=TEMP/run/(sc+'.npz')
    assert sha(file)==row['output'][file.name]
    with np.load(file) as data:
        book=data[key[-1]]
    rows=book[book['q']>0]
    assert (rows['side']==1).all()
    return rows


def signature(x):
    return int(x['day']),int(x['j']),int(x['buy']),int(x['sell']),float(x['o']),float(x['x'])


def compare(x,y):
    right={signature(r):r for r in y}
    assert len(right)==len(y)
    intervals=[[] for _ in range(17)]
    for r in y:
        i=int(r['day'])*54
        intervals[r['j']].append((i+int(r['buy']),i+int(r['sell'])))
    counts=np.zeros(3,int)
    nets=np.zeros(3,np.int64)
    same=ref=0
    for r in x:
        start=int(r['day'])*54
        left,right_end=start+int(r['buy']),start+int(r['sell'])
        match=right.pop(signature(r),None)
        if match is not None:
            code=0
            ref+=int(match['net'])
            if r['q']==match['q']:
                assert r['net']==match['net']
                same+=1
        else:
            code=1 if any(a<right_end and b>left for a,b in intervals[r['j']]) else 2
        counts[code]+=1
        nets[code]+=int(r['net'])
    rest=sum(int(z['net']) for z in right.values())
    assert nets.sum()==x['net'].sum() and rest+ref==y['net'].sum()
    return dict(count=counts,net=nets/100,same_quantity=same,reference=ref/100,other=rest/100)


def study(sc):
    keys='257A 257D 259A 261C 268A 270A 271A 295C 296A 296B 296C 297A 297D'
    books={k:read(k,sc) for k in keys.split()}
    pairs=['259A 297A','261C 297A','270A 268A','271A 268A','270A 297A','270A 295C',
           '295C 268A','296A 295C','296B 295C','296C 295C','297A 257A','297D 257D']
    result={name:compare(*(books[k] for k in name.split())) for name in pairs}
    # Long versus short on identical purchases. Partition 297 by the original signal.
    prior={(r['day'],r['j']) for r in books['257A']}
    for version in ('257','297'):
        long,short=books[version+'A'],books[version+'D']
        for field in ('day','j','buy','o','q','debit'):
            assert np.array_equal(long[field],short[field])
        kept=np.array([(r['day'],r['j']) in prior for r in long])
        assert (kept==(long['sell']!=short['sell'])).all()
        assert np.array_equal(long['net'][~kept],short['net'][~kept])
        result[version]=dict(population=len(long),changed=int(kept.sum()),
             long=long['net'][kept].sum()/100,short=short['net'][kept].sum()/100,
             extra=long['net'][~kept].sum()/100)
    return result


if __name__=='__main__':
    files=['retained.py','runner.py','RESULTS.csv','../series05/RESULTS.csv',
           '../series05/journal.jsonl','../series05/CARD257.md','CARD297.md','SERIES.csv']
    with attempt(sys.argv[1],files,FOLDER) as output:
        data={sc:study(sc) for sc in ('base','b7','late','joint','b12')}
        write(output/'RETAINED.json',data)
        print(data['base'])
