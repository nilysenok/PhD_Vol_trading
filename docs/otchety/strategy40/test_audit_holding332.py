"""Audit 332 only from constructed examples and signed receipts."""
import json

import numpy as np
import pytest

from audit_holding332 import HERE, SCENARIOS, separate, signed


def fixture():
    keys='day j buy q debit nday o x sell net'
    data=np.array([(5,0,10,1,100,6,1,2,224,100),
                   (8,1,10,2,200,-1,1,2,224,200)],
                  dtype=[(k,'int64') for k in keys.split()])
    a,u,x=[data.copy() for i in range(3)]
    a['sell'][0]=332
    a['net'][0]=177
    u['sell']=440
    u['net']=[130,240]
    x['nday']=-1
    x['net'][1]=400
    x['q'][1]=4
    x['debit'][1]=400
    return data,a,u,x,np.array([False,True]),np.array([False,True])


def test_common_reserve():
    result=separate(*fixture())
    assert result['parts']['extended']['a_t']==[77,0]
    assert result['parts']['no_N']['u_a']==[0,40]
    assert result['bridge']['a_x']==[77,-200]


@pytest.mark.parametrize('which,key,value',[(0,'nday',4),(1,'day',0),(1,'sell',440),
                                              (2,'q',17),(2,'sell',224),(3,'o',17)])
def test_wrong_association(which,key,value):
    args=fixture()
    args[which][key][0]=value
    with pytest.raises(ValueError):
        separate(*args)


def test_printed_components():
    first,source,*data,last=map(json.loads,signed(HERE/'holding332_01.jsonl',
        '64467a1953bdd9d8bad28daa9e01b3cfb78ffa909e34575f370bfe8845047a16').splitlines())
    assert first['event']=='START' and source['run']=='r332a' and last['event']=='PASS'
    assert last['books']==44 and set(SCENARIOS)=={r['mode'] for r in data}
    for path,pin in first['code'].items():
        signed(HERE/path,pin)
    rows={r['mode']:r for r in data}
    base=rows['base']
    for r in data:
        p=r['parts']
        assert min(p['no_N']['u_a'])>0
        assert all(sum(p[k]['u_a'])<0 for k in ('extended','other_N'))
    assert sum(sum(r['bridge']['a_x'])>0 for r in data)==6
    assert [sum(rows[k]['bridge']['a_x']) for k in ('base','late','joint')]==[-239560,-9403815,2834532]
    p=base['parts']
    more=p['extended']
    assert [sum(p[k]['buys']) for k in ('extended','other_N','no_N')]==[97,91,551]
    assert more['a_t']==[8607712,27515087] and more['u_a']==[-8005457,-3596015]
    assert p['other_N']['u_a']==[3611494,-13523364] and p['no_N']['u_a']==[57380722,39023112]
    assert sum(sum(r['u_a']) for r in p.values())==74890492
    assert sum(more['u_a'])+sum(p['other_N']['u_a'])==-21513342
    u_t=sum(sum(r['u_t']) for r in p.values())
    assert u_t==111013291 and round(10000*u_t/sum(sum(r['u_nights']) for r in p.values()),2)==8.70
    assert round(10000*sum(more['a_t'])/sum(more['a_nights']),2)==45.47
    b=base['bridge']
    assert [sum(b[k]) for k in ('skipped','missed','size')]==[348,33781141,-2581218]
    assert b['a_x']==[-8674623,8435063]
