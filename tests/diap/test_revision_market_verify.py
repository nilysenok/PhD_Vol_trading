"""Only generated D-212 paths and disposable sealed publications."""
from pathlib import Path
import sys
import json
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_market_verify as v
from revision_market_check_fixtures import books,ref
import revision_market_author as a
import revision_market_check as b
import revision_counter_author as c


@pytest.fixture(scope='module')
def panel():
    return a.derive(books())


def test_independent(panel):
    other=b.derive(books())
    v.reconcile(panel,'A')
    v.reconcile(other,'A')
    for k in panel:
        assert v.compare(k,panel[k],other[k])<=2e-12


def test_counter(panel):
    z=c.derive(*(panel[k] for k in 'DTF'),{i:x['positions'] for i,x in books().items()},ref())
    v.reconcile(z,'B')


@pytest.mark.parametrize('col,value',[('net',9.),('net',None),('i',999),('buy',55)])
def test_bad_row(panel,col,value):
    d=panel['D'].copy()
    d.loc[d.index[0],col]=value
    with pytest.raises(ValueError):
        v.compare('D',panel['D'],d)


def test_sign(panel):
    d=panel['D'].copy()
    bad=d.copy()
    d['net']=1e-19
    bad['net']=-1e-19
    with pytest.raises(ValueError,match='sign'):
        v.compare('D',d,bad)


def seal(path,role,panel):
    path.mkdir()
    hashes={}
    for k,f in panel.items():
        name=k+'.parquet'
        data=f.to_parquet(index=False)
        (path/name).write_bytes(data)
        hashes[name]=v.sha(data)
    m=json.dumps(dict(stage='A',ids=v.IDS,role=role,inputs={'generated':'fixture'},ref=ref(),sha256=hashes)).encode()
    (path/'manifest.json').write_bytes(m)
    journal=[dict(status='START',unit='run')]
    for u in ['meta124','meta125','meta126','meta128',*v.IDS]:
        journal.extend(dict(status=s,unit=u) for s in ('START','SUCCESS'))
    journal.append(dict(status='SUCCESS',unit='run',manifest_sha256=v.sha(m)))
    (path/'journal.jsonl').write_text(''.join(json.dumps(j)+'\n' for j in journal))


def test_seals(panel,tmp_path):
    p=tmp_path.resolve()
    l,r=p/'l',p/'r'
    seal(l,'author',panel)
    seal(r,'independent',panel)
    assert v.verify('A',l,r)['status']=='PASS'
    (l/'D.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):
        v.write(p/'result','A',l,r)
    assert json.loads((p/'result').read_bytes())['status']=='ERROR'
    with pytest.raises(FileExistsError):
        v.write(p/'result','A',l,r)
    log=r/'journal.jsonl'
    log.write_text(log.read_text().replace('meta125','meta124'))
    with pytest.raises(ValueError,match='terminal'):
        v.publication(r,'A','independent')


def test_slices(panel,tmp_path):
    p=tmp_path.resolve()
    l,r=p/'author',p/'independent'
    seal(l,'author',panel)
    seal(r,'independent',b.derive(books()))
    target=p/'proof'
    v.write(target,'A',l,r)
    v.slices(p/'result',target,v.sha(target.read_bytes()),l,r)
    log=(p/'result'/'journal.jsonl').read_text().splitlines()
    assert [json.loads(x)['status'] for x in log]==['START','SAVED','SAVED','SUCCESS']


@pytest.mark.parametrize('bad',[1e-8,-1e-20,None,True])
def test_bad_slices(bad):
    with pytest.raises(ValueError):
        v.nested({'k':[1e-20]},{'k':[bad]})
