from copy import deepcopy
from pathlib import Path
import pytest
from s506.budget02 import ROOT,CAP,RESERVE,admission,allowance,check_version,Meter
from s506.budget02 import META,SLOT,MIB,FIELDS,replay,packed,digest


def report(samples,size=MIB,pending=0):
    return dict(records=samples,fields=list(FIELDS),sha256=digest(packed(samples)),
                pending=pending,reserve=RESERVE,limit=allowance(size),oracle=size)


def test_same_writer_only_envelope_change():
    check_version()
    values=dict(root=ROOT/'author',role='author',limit=allowance(MIB),reserve=RESERVE,pending=CAP,size=MIB)
    admission(**values)
    for k,x in [('root',ROOT/'independent'),('role','independent'),('limit',CAP),
                ('reserve',RESERVE-1),('pending',CAP-1),('size',MIB-1)]:
        with pytest.raises(ValueError):
            admission(**dict(values,**{k:x}))


def sample(tmp_path,pending=0):
    free=[20*1024*MIB]
    records=[]
    budget=Meter(tmp_path,allowance(MIB),pending,records,lambda:free[0])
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
    b=Meter(target,allowance(MIB),CAP,rows,lambda:free[0])
    b.plan(10*MIB)
    a=b.limit-b.margin-b.remaining-b.estimate
    b.check(a,META)
    with pytest.raises(OSError):
        b.check(a+int(which!='VOLUME'),META+int(which!='ROLE'))
    assert rows[-1][-1]==which
    assert replay(report(rows,pending=CAP),False)['stops']==[len(rows)-1]
    with pytest.raises(ValueError):
        replay(report(rows,pending=CAP),True)


def test_storage_probe():
    from s506.matrix02 import method, CODE
    from s506.storage import Books
    from s506.budget02 import Books02
    assert method()['sources']==CODE
    for name in ('attempt','save_book','aborted','finish','inputs','guard','plan'):
        assert getattr(Books02,name) is getattr(Books,name)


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
