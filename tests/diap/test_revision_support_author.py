"""Generated REF entry-only projections and artificial publication fixtures."""
import io
import json
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_support_author as a


def table():
    rows = []
    for i,n in ((0,973),(1,844)):
        for t in sorted(a.PAPERS):
            rows.append((i,t,'2018-12-31T18:20:00'))
            rows.append((i,t,'2019-01-01T18:59:59'))
        for d in pd.date_range('2015-01-01',periods=n-34):
            rows.append((i,'AFLT',d.strftime('%Y-%m-%dT18:20:00')))
    return pd.DataFrame(sorted(rows),columns=['i','t','entry'])


def test_all_papers():
    out = a.process(table())
    assert set(out)=={'S5/R1','S5/R2','S6/R1','S6/R2'}
    for k,item in out.items():
        d = '2018-12-31' if k.endswith('R1') else '2019-01-01'
        assert item==dict(dates=1,tickers=17,keys=[[d,t] for t in sorted(a.PAPERS)],possible=False)


@pytest.mark.parametrize('days,tickers,possible',[(20,5,True),(19,5,False),(20,4,False),(20,1,False),(0,0,False)])
def test_threshold(days,tickers,possible):
    g = {str(i):set(sorted(a.PAPERS)[:tickers]) for i in range(days)}
    g['extra'] = {'VTBR'}
    v = a.summarize(g)
    assert v['possible'] is possible
    assert v['tickers']==(tickers if tickers>1 else 0)
    assert len(v['keys'])==(days*tickers if tickers>1 else 0)


@pytest.mark.parametrize('bad',['2015-01-01T18:19:59','2015-01-01T19:00:00','2015-01-01T18:30:00Z',
                                '2015-01-01 18:25:00','2015-01-01T18:20:60','2014-12-31T18:20:00',
                                '2021-12-31T18:20:00','2015-02-29T18:25:00','2015-01-01T18:20:00.0',None])
def test_stamp(bad):
    b = table()
    b.loc[0,'entry'] = bad
    with pytest.raises(ValueError):
        a.process(b)


@pytest.mark.parametrize('bad',['paper','order','same_day','count','scope','type','column'])
def test_scope(bad):
    b = table()
    if bad=='paper':
        b.loc[0,'t']='X'
    if bad=='order':
        b = b.iloc[::-1]
    if bad=='same_day':
        b.loc[1,'entry']='2015-01-01T18:35:00'
    if bad=='count':
        b = b.iloc[1:]
    if bad=='scope':
        b.loc[0,'i']=2
    if bad=='type':
        b['i']=b.i.astype(float)
    if bad=='column':
        b['net']=0
    with pytest.raises(ValueError):
        a.process(b)


def test_right_bound():
    b=table()
    b.loc[len(b)-1,'entry']='2021-12-30T18:59:59'
    assert a.process(b)['S6/R2']['tickers']==16


@pytest.fixture
def setup(tmp_path,monkeypatch):
    state = tmp_path/'state'
    src = state/'revision_market_author_01'
    src.mkdir(parents=True)
    (tmp_path/'kartochki').mkdir()
    (tmp_path/'krugi').mkdir()
    (tmp_path/'krugi/revision_market_verify.py').write_bytes(b'fake verifier')
    (tmp_path/'kartochki/REVISION_PORTFOLIO_SUPPORT.md').write_bytes(b'test')
    monkeypatch.setattr(a,'CONTRACT',a.sha(b'test'))
    monkeypatch.setattr(a,'STATE',state)
    out = state/'revision_support_author_01'
    evidence = json.dumps(dict(status='PASS',stage='A',author_sha256='m',journals=['j','k'])).encode()
    (state/'revision_market_compare_01.json').write_bytes(evidence)
    monkeypatch.setattr(a,'COMPARE',a.sha(evidence))
    df=table()
    df.loc[len(df)] = [5,'fake','never read']
    df['secret']='not allowed'
    data = df.to_parquet(index=False)
    (src/'T.parquet').write_bytes(data)
    def fake(path,stage,role):
        assert (path,stage,role)==(src,'A','author')
        assert json.loads((out/'journal.jsonl').read_text())['status']=='START'
        return {'sha256':{'T.parquet':a.sha(data)}},'m','j'
    monkeypatch.setattr(a,'publication',fake)
    return state,src,out


def test_bind(setup,monkeypatch):
    _,_,out=setup
    reader = a.pd.read_parquet
    def probe(buf,columns,filters):
        assert isinstance(buf,io.BytesIO)
        assert columns==['i','t','entry'] and filters==[('i','in',[0,1])]
        return reader(buf,columns=columns,filters=filters)
    monkeypatch.setattr(a.pd,'read_parquet',probe)
    a.main()
    buf = (out/'result.json').read_bytes()
    assert json.loads(buf)==a.process(table())
    assert b'secret' not in buf
    start,end=map(json.loads,(out/'journal.jsonl').read_text().splitlines())
    assert end['status']=='SUCCESS' and end['sha256']==a.sha(buf)
    assert start['status']=='START' and not start['inputs']
    with pytest.raises(FileExistsError):
        a.main()


@pytest.mark.parametrize('bad',['sha','manifest','log','interrupt','compare'])
def test_failure(setup,monkeypatch,bad):
    state,src,out = setup
    pub = a.publication
    def broken(*args):
        if bad=='interrupt':
            raise KeyboardInterrupt
        m,h,j = pub(*args)
        return m,'z' if bad=='manifest' else h,'y' if bad=='log' else j
    monkeypatch.setattr(a,'publication',broken)
    if bad=='sha':
        (src/'T.parquet').write_bytes(b'x')
    if bad=='compare':
        (state/'revision_market_compare_01.json').write_bytes(b'y')
    with pytest.raises(KeyboardInterrupt if bad=='interrupt' else ValueError):
        a.main()
    items=list(map(json.loads,(out/'journal.jsonl').read_text().splitlines()))
    assert [v['status'] for v in items]==['START','INTERRUPTED' if bad=='interrupt' else 'ERROR']
    assert not (out/'result.json').exists()
