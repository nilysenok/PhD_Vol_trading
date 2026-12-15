from itertools import combinations
import numpy as np
from models_v2.gl3v.gibrid import queue790 as r


def brute(rows,k):
    total=count=0
    for a,b in combinations(rows,2):
        if k==4 and a[2]!=b[2]:
            continue
        x,y=a[3][k]
        u,v=b[3][k]
        total+=(x-u)*(y-v)
        count+=1
    return count,total


def test_exact():
    records={}
    for i in range(17):
        days=np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')[::1+i%2]
        rows=[]
        for j,t in enumerate(days[3:]):
            obj=(days[j],(j%3,),j*j-i,10**24*(j+1),10**20*(i+3))
            rows.append(r.target(obj,(i+j+1)*1.e-6,1.e-4,t))
        records[i]=(len(days),rows)
        for k in range(5):
            n,v,touch=r.pairs(rows,k)
            assert (n,v)==brute(rows,k)
            for day in days:
                sub=[a for a in rows if day not in a[:2]]
                assert v-touch[day]==brute(sub,k)[1]
    out=dict(summary=[],detail=[])
    r.summary({},records,out)
    for k,item in enumerate(out['summary']):
        assert item['D']==sum(brute(rows,k)[1] for n,rows in records.values())
        assert item['min_name']==min(item['D']-brute(rows,k)[1] for n,rows in records.values())


def test_empty():
    out=dict(summary=[],detail=[])
    r.summary({},{i:(0,[]) for i in range(17)},out)
    assert all(not a['ready'] and not a['raw'] and a['first_min']=='' for a in out['summary'])
    z=[r.target((i,i,5,3,7),i+2,1,i+5) for i in range(15)]
    assert r.pairs(z,4)[:2]==(0,0) and r.pairs(z,1)[1]==0


def test_normalization():
    rows=[r.target((1,0,22*10**9,1,1),2.,2.,3),r.target((2,0,33*10**9,3,2),3.,2.,4)]
    assert r.pairs(rows,0)[1]>0>r.pairs(rows,1)[1]
    assert r.pairs(rows,2)[1]==r.pairs(rows,1)[1]+r.pairs(rows,3)[1]


def test_cut():
    d=np.arange('2016-01-01','2016-01-10',dtype='datetime64[D]')[::2]
    items=[(0,j,5,3,2) for j in range(len(d))]
    for j,s in enumerate(d):
        x=r.feature(d,items,s,.01)
        assert x==r.feature(d[:j],items[:j],s,.01)
        assert x==r.feature(d,items[:j]+[None]*(len(d)-j),s,.01)
        if j:
            assert x[0]==d[j-1] and x[1][-1]
