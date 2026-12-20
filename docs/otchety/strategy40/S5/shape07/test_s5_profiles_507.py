"""Only invented rows. No release, no trading inputs, no journal."""
from decimal import Decimal as D
import pytest
from shape07 import profiles as p, runner as v


def row(basis='B',size=2,sold=None):
    if sold is None:
        sold=size
    r=dict(basis=basis,part='R1',label='B_R',n=size,mass=D(size),
           tickers=int(bool(size)),dates=size,nominal_money='0' if size else None)
    for k in p.FEATURES:
        m=size
        if basis.removeprefix('E_') not in p.RETURN and k in p.PIVOT:
            m=0
        if k in ('holding','hold_minutes','missed','after_noon'):
            m=sold
        r[k+'_mass']=D(m)
        r[k]=D(0) if m else None
    if size:
        r.update(j=3,hit_minutes=30,wait_minutes=10,above=2,after_j=1,
                 turn=D(float(p.UNIT))*(1+D(sold)/size),pre_open=D('.001'),
                 before=D('.005'),hit=D('.004'))
        if r['r_mass']:
            r.update(r=2,r_move=D('.002'),from_r=D('.002'))
    return r


def artificial():
    t=dict(cells=[],support=[],shapes=[])
    for prefix in ('','E_'):
        for part in p.PARTS:
            for label in sorted(p.LABELS):
                scope=dict(label=label,part=part,book=prefix+label,combined=bool(prefix))
                ref=dict(scope,weight=1)
                t['support'].append(ref)
                for side in (0,1):
                    basis=prefix+(label[0] if side and label in p.BASE else p.SIDE[label])
                    n=side+1
                    for key,val in [('n',n),('tickers',1),('dates',n)]:
                        ref['raw'+str(side)+'_'+key]=ref['matched'+str(side)+'_'+key]=val
                    t['cells'].append(dict(scope,side=side,n=n,opposite=3-n,mass=1,j=3,ticker='TMP',
                        length=5 if label.endswith('_R') else 0,early=True,weight='1/'+str(n)))
                    for stage in p.STAGES:
                        r=row(basis,0 if stage=='lost' else 1 if stage=='weighted' else n)
                        r.update(scope,side=side,stage=stage)
                        if stage=='weighted':
                            r.update(n=n,dates=n)
                        t['shapes'].append(r)
    return t


@pytest.mark.parametrize('sold',[0,1,2])
@pytest.mark.parametrize('basis',['B','E_B','BR','B2','BY','AJ','Q','E_A'])
def test_validate(sold,basis):
    p.validate(row(basis,sold=sold))
    p.validate(row(basis,0))


@pytest.mark.parametrize('k,bad',[('n',0),('mass',0),('j',6),('above',3),('hit_minutes',20),
      ('same_p_mass',9),('dates',3),('turn',2),('paid',2),('wait_minutes',9),
      ('r',3),('r_move',1),('holding',1),('before',0),('after_noon_mass',0),
      ('net',1),('r_mass',0),('visited',-1),('missed_mass',1),('net_mass',1)])
def test_bad_row(k,bad):
    with pytest.raises(AssertionError):
        p.validate(dict(row(),**{k:bad}))


def test_side_sums():
    a,b,c=row(size=3),row(size=2),row(size=1)
    p.split(a,b,c,b)
    a['noon']=1
    with pytest.raises(AssertionError):
        p.split(a,b,c,b)


def test_scaling():
    assert p.triple(row(),row(),'hit')=='40,00000 / 40,00000 / 0'
    assert p.triple(row(),row(size=0),'hit')=='40,00000 / — / —'
    assert p.triple(row(),row(),'wait_minutes')=='10,00000 / 10,00000 / 0'


def test_complete():
    t=artificial()
    files=p.pages(t)
    assert len(files)==3 and sum(map(len,files.values()))<v.LIMIT-24576
    for data in files.values():
        assert data.count(b'\n| ')==321 and p.WARNING.encode() in data
        assert len(data.splitlines())<=500
    saved={k:dict(sha=v.digest(b),bytes=len(b),lines=len(b.splitlines())) for k,b in files.items()}
    v.compare(files,saved)
    with pytest.raises(AssertionError):
        v.compare(files,{})
    with pytest.raises(AssertionError):
        v.output({})


@pytest.mark.parametrize('name,key,bad',[('support','weight',2),('cells','early',False),
      ('cells','j',4),('cells','opposite',0),('shapes','side',1),('shapes','basis','WRONG')])
def test_bad_key(name,key,bad):
    data=artificial()
    data[name][0][key]=bad
    with pytest.raises(AssertionError):
        list(p.pairs(data))


def test_bounds():
    with pytest.raises(ValueError):
        v.run('02','0'*64)
