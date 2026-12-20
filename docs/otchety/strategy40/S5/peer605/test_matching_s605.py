from decimal import Decimal as D
import pytest
from peer605.matching import groups,Checks,side_check,ORIENT,STAGES
from peer605.finance import amounts


def rows():
    data=[]
    for stage in STAGES:
        for k in ORIENT:
            lost=stage=='lost'
            active=not lost and k in ('plus','all')
            value=0 if not active else 1 if stage=='weighted' else 2
            data.append(dict(side='left',stage=stage,orientation=k,mass=str(value),
                  net=str(value/100),loss='0',buys='2' if active else '0',
                  dates='2' if active else '0',papers='1' if active else '0',
                  mean='0.01' if active else '',share='' if lost else str(int(active)),
                  bp='' if lost else '100' if active else '0'))
    return data


def apply(t):
    q=dict(left_buys='2',left_dates='2',left_papers='1',weight='1')
    return side_check(t,q,'left',Checks().close)


def test_weighted():
    assert apply(rows())['mass']=='1'
    assert len(groups())==200
    assert ('A','AJ','R1','D_left') in groups()
    assert ('CG','CF','R2','D_left') not in groups()


@pytest.mark.parametrize('i,k,v',[(12,'bp','99'),(9,'mean','0'),(8,'bp','0'),(0,'mass','5'),
                            (6,'net','0.005'),(15,'buys','3'),(13,'mass','1'),(4,'loss','-0.1')])
def test_changed_mass(i,k,v):
    t=rows()
    t[i][k]=v
    with pytest.raises(ValueError):
        apply(t)


def test_components():
    r=dict(net='0.0040',gn='0.003',gi='0',b='0.002',dv='0',fee='0.001',rf='0.0001',xs='0.0039',u='2')
    c=Checks()
    amounts(r,c.close)
    assert c.n==3 and c.worst==0
    with pytest.raises(ValueError):
        amounts(dict(r,net='0.0039'),c.close)
