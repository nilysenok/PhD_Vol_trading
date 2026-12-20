"""Fake signatures and payloads only. Exercise all permitted input positions."""
import pytest
from peer606 import review_input as loader
from peer606.authorized import Bindings
from peer606.matrix import digest
from peer606.record import packed
from peer606.test_public_peer_s606 import counter
from peer606.test_authorized_s606 import fixture


def invented(full):
    data,files,n,headers=fixture(full)
    a=dict(event='START',calls=0,limit=24*2**20,plan='e'*64,pair='a'*64)
    b=dict(event='SUCCESS',calls=0,files={k:{'rows':v['rows'],'sha':v['sha']}
                                       for k,v in files.items()},seconds=1.5)
    return data,n,headers,a,b


def test_reader(monkeypatch):
    data,n,headers,a,b=invented(True)
    summary=packed(a)+packed(b)
    prior=packed(counter())
    monkeypatch.setattr('peer606.authorized.COUNT_HASH',digest(prior))
    request=Bindings('d'*9,digest(summary),n,count=digest(prior))
    visits=[]
    def mock(path,revision):
        visits.append((path.name,revision))
        if path.name=='summary01.jsonl':
            return summary
        if path.name=='S606_COUNT_01.json':
            return prior
        assert path.parent==loader.S6/'tables'
        return data[path.stem]
    result=loader.inspect(request,headers,mock,lambda *a:dict(mock=True))
    assert len(set(visits))==len(visits)==41
    assert visits[:2]==[('S606_COUNT_01.json','e388d2c4b'),('summary01.jsonl','d'*9)]
    assert result['N']==21030 and result['rows']==n and result['supplement']['mock']
    assert result['extra_error']<=2e-12


@pytest.mark.parametrize('bad',['grant','plan','pair','limit','file','rows','call','stop','sha'])
def test_bad_entry(bad):
    data,n,headers,a,b=invented(False)
    if bad in ('plan','pair','limit'):
        a[bad]=''
    if bad=='file':
        b['files']['../x']=b['files'].pop('days')
    if bad=='rows':
        b['files']['C']['rows']=1.5
    if bad=='call':
        a['calls']=1
    if bad=='stop':
        b['event']='STOP'
    if bad=='sha':
        b['files']['C']['sha']='0'
    raw=packed(a)+packed(b)
    pin=digest(raw) if bad!='grant' else '0'*64
    with pytest.raises(ValueError):
        loader.journal(raw,pin)
