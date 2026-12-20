from copy import deepcopy
import pytest
from s507.meter import TEMP,CAPS,RESERVE,admission,allowance,Meter
from s507.meter import META,SLOT,MIB,FIELDS,replay,packed,digest


ROOT=TEMP/'candidate507_matrix_01'
CAP=CAPS['matrix']


def report(samples,size=MIB,pending=0):
    return dict(mode='matrix',records=samples,fields=list(FIELDS),sha256=digest(packed(samples)),
                pending=pending,reserve=RESERVE,limit=allowance(size,'matrix'),oracle=size)


def test_mode_and_envelope():
    assert CAPS==dict(cash=256*MIB,positive=256*MIB,matrix=512*MIB)
    values=dict(mode='matrix',root=ROOT/'author',role='author',limit=allowance(MIB,'matrix'),reserve=RESERVE,pending=CAP,size=MIB)
    admission(**values)
    for k,x in [('root',ROOT/'independent'),('role','independent'),('limit',CAP),
                ('reserve',RESERVE-1),('pending',CAP-1),('size',MIB-1),('mode','cash')]:
        with pytest.raises(ValueError):
            admission(**dict(values,**{k:x}))


def sample(tmp_path,pending=0):
    free=[20*1024*MIB]
    records=[]
    budget=Meter(tmp_path,allowance(MIB,'matrix'),pending,records,lambda:free[0])
    budget.plan(10*MIB)
    return free,records,budget


def test_replay_fall_not_net_and_tamper(tmp_path):
    free,rows,b=sample(tmp_path)
    for x in (-1024,512,-512):
        free[0]+=x
        b.check()
    a=replay(report(rows),True)
    assert a['observed']==b.observed==1536 and a['maximum_drop']==1024
    for i,x in [(4,1024),(5,CAP),(6,-1),(10,'ROLE')]:
        copy=deepcopy(rows)
        copy[-1][i]=x
        with pytest.raises(ValueError):
            replay(report(copy),True)


@pytest.mark.parametrize('which',['ROLE','VOLUME','BOTH'])
def test_exact_boundaries(tmp_path,which):
    free,rows,b=sample(tmp_path,CAP)
    lower=RESERVE+CAP+b.remaining+SLOT+2*META+META
    permitted=lower if which!='ROLE' else lower+CAP
    free[0]=permitted
    # Fresh meter starting on the boundary, with no preceding drop.
    target=tmp_path/'second'
    target.mkdir()
    rows=[]
    b=Meter(target,allowance(MIB,'matrix'),CAP,rows,lambda:free[0])
    b.plan(10*MIB)
    a=b.limit-b.margin-b.remaining-b.estimate
    b.check(a,META)
    with pytest.raises(OSError):
        b.check(a+int(which!='VOLUME'),META+int(which!='ROLE'))
    assert rows[-1][-1]==which
    assert replay(report(rows,pending=CAP),False)['stops']==[len(rows)-1]
    with pytest.raises(ValueError):
        replay(report(rows,pending=CAP),True)


def test_torn_signature_and_emergency(tmp_path):
    free,rows,b=sample(tmp_path)
    u=report(rows)
    u['records'][1][-1]='ROLE'
    with pytest.raises(ValueError,match='binding'):
        replay(u,False)
    rows[1][-1]='PASS'
    b.used=True
    b._measure()
    assert rows[-1][1]=='EMERGENCY'
    replay(report(rows),False)
    with pytest.raises(ValueError):
        replay(report(rows),True)


def test_reject_real_and_stop_in_chain(monkeypatch,tmp_path):
    from s507 import smoke
    monkeypatch.setattr(smoke,'TEMP',tmp_path)
    with pytest.raises(ValueError):
        smoke.run('R')
    assert smoke.previous('cash',{})==({},set())
    root=tmp_path/'candidate507_cash_01'
    root.mkdir()
    rows=[dict(status='START',mode='cash',name=root.name,calls_R=0,sources={},previous={})]
    rows.extend(dict(status='OTHER') for i in range(8))
    rows.extend(dict(status='CALL',start=dict(attempt_id=str(i))) for i in range(52))
    rows.append(dict(status='SUCCESS'))
    def check():
        payload=b''.join(map(packed,rows))
        monkeypatch.setattr(smoke,'checked_bytes',lambda _:payload)
        monkeypatch.setattr(smoke,'sha',lambda _:digest(payload))
        return smoke.previous('positive',{})
    links,ids=check()
    assert len(ids)==52 and list(links)==['cash']
    rows[-1]['status']='ERROR'
    with pytest.raises(ValueError,match='predecessor'):
        check()
    rows[-1]['status']='SUCCESS'
    rows[-2]=rows[-3]
    with pytest.raises(ValueError,match='duplicate'):
        check()
    with pytest.raises(ValueError,match='one attempt'):
        smoke.run('cash')
