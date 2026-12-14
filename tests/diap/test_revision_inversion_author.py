"""Wholly generated pre-update debt, order and journal checks."""
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_inversion_author as a

A,B,C = a.PAPERS[:3]
D1,D2,D3 = '2018-12-30','2018-12-31','2019-01-01'
DATES = sorted([d.date().isoformat() for d in pd.date_range('2015-01-01','2018-12-31')]+
               [d.date().isoformat() for d in pd.date_range('2019-01-01',periods=303)]+['2021-12-30'])
assert len(DATES)==1765


def groups():
    g = {s:dict(keys=[],dates=0,tickers=0,possible=False) for s in a.PARTS}
    g['S5/R2'] = dict(keys=[[D3,A],[D3,B],[D3,C]],dates=1,tickers=3,possible=False)
    return g


def panel():
    values = {(A,D1):-9.,(B,D2):-5.,(C,D2):-6.,(B,D3):9.,(C,D3):9.}
    return pd.DataFrame([(i,t,d,values.get((t,d),0.) if not i else 0.) for i in [0,1] for t in a.PAPERS
                        for d in DATES],columns=['i','t','d','net'])


def test_trace():
    result = a.process(panel(),groups())
    g = result['groups']
    assert len(g)==12
    expected = [[D3,A,B],[D3,A,C]]
    assert g['S5/R2/REVERSE']['pairs']==g['S5/R2/DEPTH']['pairs']==expected
    def tag(t):
        return hashlib.sha256(f'{D3}|{t}'.encode()).digest()
    assert g['S5/R2/NEUTRAL']['pairs']==[r for r in expected if tag(r[2])<tag(A)]
    assert not any(v['possible'] for v in g.values())
    assert all(not v['pairs'] for k,v in g.items() if not k.startswith('S5/R2/'))
    trace = hashlib.sha256()
    for i in [0,1]:
        for day in DATES:
            for t in a.PAPERS:
                x = depth = weight = 0
                if i==0:
                    if t==A:
                        depth = 9 if day>D1 else 0
                        x = -9 if day==D1 else 0
                    elif t in (B,C):
                        v = 5 if t==B else 6
                        x = -v if day==D2 else 9 if day==D3 else 0
                        depth = weight = v if day==D3 else 0
                suffix = '|'.join(str(n*10**12) for n in (x,depth,weight))
                trace.update(f'{i}|{day}|{t}|{suffix}\n'.encode())
    assert result['trace']==trace.hexdigest()


def test_fifo():
    books = {t:{} for t in a.PAPERS}
    a.settle(books[A],D1,-10)
    a.settle(books[A],D2,-20)
    a.settle(books[B],D1,-3)
    a.settle(books[C],D2,-4)
    a.settle(books[A],D3,17)
    assert books[A]=={D2:13}
    assert a.snapshot(books)[A]==(13,13) and a.snapshot(books)[B]==(3,0)
    a.settle(books[C],D3,5)
    assert a.snapshot(books)[A]==(13,0)


@pytest.mark.parametrize('sign',[-1,1])
def test_exact_rounding(sign):
    assert a.ticks(sign/8192)==sign*122070312
    assert a.ticks(sign*3/8192)==sign*366210938
    assert a.ticks(sign*math.nextafter(1/8192,math.inf))==sign*122070313
    assert a.ticks(sign*2.**100)==sign*2**100*10**12


def test_strict_tie_and_comparison():
    equal = dict.fromkeys(a.PAPERS,(1,1))
    assert not list(a.inversions(D3,equal,[A,B]))
    equal[B]=(1,2)
    equal[C]=(1,0)
    pairs = dict(a.inversions(D3,equal,[A,B]))
    assert pairs['REVERSE']==[D3,A,B]
    assert ('DEPTH' in pairs)==('NEUTRAL' in pairs)


@pytest.mark.parametrize('n,l,r,ok',[(20,5,5,True),(19,5,5,False),(20,4,5,False),(20,5,4,False)])
def test_counts(n,l,r,ok):
    result = a.summary([[DATES[i],a.PAPERS[i%l],a.PAPERS[7+i%r]] for i in range(n)])
    assert result['possible'] is ok and result['dates']==n and result['left']==l and result['right']==r


@pytest.mark.parametrize('case',['group','order','duplicate','single','foreign','period','counts','bool','day'])
def test_sparse_errors(case):
    g=groups()
    z=g['S5/R2']
    if case=='group':
        del g['S6/R1']
    if case=='order':
        z['keys'].reverse()
    if case=='duplicate':
        z['keys'].append([D3,C])
    if case=='single':
        z.update(keys=[[D3,A]],tickers=1)
    if case=='foreign':
        z['keys'][2][1]='ZZZ'
    if case=='period':
        z['keys'][0][0]=D2
    if case=='counts':
        z['dates']=True
    if case=='bool':
        z['possible']=0
    if case=='day':
        z['keys'][2][0]='2019-02-29'
    with pytest.raises(ValueError):
        a.support(g)


@pytest.mark.parametrize('case',['nan','type','unsorted','dup','calendar','absent','paper','short','time'])
def test_grid_errors(case):
    b=panel()
    g=groups()
    if case=='nan':
        b.loc[0,'net']=float('inf')
    if case=='type':
        b['net']=b.net.astype('float32')
    if case=='unsorted':
        b=b.iloc[::-1]
    if case=='dup':
        b.loc[1,'d']=DATES[0]
    if case=='calendar':
        b.loc[len(b)-1,'d']='2021-12-29'
    if case=='absent':
        for k in g['S5/R2']['keys']:
            k[0]='2021-12-29'
    if case=='paper':
        b.loc[0,'t']='ZZZ'
    if case=='short':
        b=b.iloc[1:]
    if case=='time':
        b.loc[0,'d']='2014-12-31'
    with pytest.raises(ValueError):
        a.process(b,g)


@pytest.mark.parametrize('bad',[None,'journal','result','manifest','D'])
def test_seals(tmp_path,monkeypatch,bad):
    old=tmp_path/'revision_support_author_01'
    src=tmp_path/'revision_market_author_01'
    old.mkdir()
    src.mkdir()
    monkeypatch.setattr(a,'STATE',tmp_path)
    b=json.dumps(groups()).encode()
    log=b'{"status":"START"}\n'+json.dumps(dict(status='SUCCESS',sha256=a.sha(b))).encode()
    monkeypatch.setattr(a,'JOURNAL',a.sha(log))
    (old/'journal.jsonl').write_bytes(log+(b'x' if bad=='journal' else b''))
    (old/'result.json').write_bytes(b+(b'x' if bad=='result' else b''))
    evidence=json.dumps(dict(stage='A',status='PASS',author_sha256='m',journals=['j','k'])).encode()
    (tmp_path/'revision_market_compare_01.json').write_bytes(evidence)
    monkeypatch.setattr(a,'COMPARE',a.sha(evidence))
    raw=b'generated'
    (src/'D.parquet').write_bytes(raw+(b'x' if bad=='D' else b''))
    def pub(root,stage,role):
        assert (root,stage,role)==(src,'A','author')
        return dict(sha256={'D.parquet':a.sha(raw)}),'wrong' if bad=='manifest' else 'm','j'
    monkeypatch.setattr(a,'publication',pub)
    def parquet(buf,columns,filters):
        assert isinstance(buf,io.BytesIO) and buf.read()==raw
        assert columns==['i','t','d','net'] and filters==[('i','in',[0,1])]
        return 'sealed'
    monkeypatch.setattr(a.pd,'read_parquet',parquet)
    if bad:
        with pytest.raises(ValueError):
            a.prior({})
            a.load({})
    else:
        assert a.prior({})==groups() and a.load({})=='sealed'
