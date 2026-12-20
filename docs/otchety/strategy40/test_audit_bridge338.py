import json
import numpy as np
import pytest

from audit_bridge338 import HERE, SCENARIOS, old_paths, signed

PIN='9d6e1586d87326e132cdb954f7971102b11fb54c46b0a47d962edf5080ecf4b2'


def confirmed():
    rows=list(map(json.loads,signed(HERE/'bridge338_02.jsonl',PIN).splitlines()))
    assert rows[-1]['event']=='PASS' and rows[-1]['books']==110 and all(r['calls']==0 for r in rows)
    assert [r['number'] for r in rows if r['event']=='SOURCE']==[332,338]
    assert [r['mode'] for r in rows if r['event']=='MATCH']==list(SCENARIOS)
    return {r['mode']:r for r in rows if r['event']=='MATCH'}


def test_scopes_and_contributions():
    item=confirmed()['base']
    free=item['no_signal']
    assert free['buys']==[292,259] and sum(free['differences'])==77
    assert [sum(free[k]) for k in ('old','new','common')]==[96403834,96026779,96010277]
    b=item['tagged']['B']
    assert b['changed']==[40,57] and sum(b['prior'])==36122799 and sum(b['new'])==35827258
    assert sum(b['total'])==131854037
    for part in range(2):
        for k in ('old','new'):
            assert free[k][part]==free['common'][part]+free[k+'_size'][part]
        assert b['total'][part]==b['new'][part]+free['new'][part]
        assert b['new'][part]==b['prior'][part]+b['size'][part]


def test_benchmarks_change_the_sign():
    rows=confirmed()
    for mode in ('base','late','joint','b7','b12'):
        tests=rows[mode]['versus']
        assert min(tests['T']['stock'])>0 and tests['U']['stock'][0]<0
    assert rows['base']['versus']['U']['stock']==[-2128322,5083703]
    assert rows['joint']['versus']['A']['stock'][1]==-1830594
    assert sum(item['versus']['U']['stock'][0]<0 for item in rows.values())==9


def test_money_tables():
    def show(cents):
        whole,fraction=divmod(abs(cents),100)
        return ('−' if cents<0 else '')+f'{whole:,}'.replace(',',' ')+f',{fraction:02d}'
    report=(HERE/'S2_BRIDGE338.md').read_text()
    rows=confirmed()
    for arm in 'TAUX':
        values=[x for mode in ('base','joint') for x in rows[mode]['versus'][arm]['stock']]
        assert '| '+arm+' | '+' | '.join(map(show,values))+' |' in report
    free=rows['base']['no_signal']
    for i,period in enumerate(('2015–2018','2019–2021','Всего')):
        raw=[free[k][i] if i<2 else sum(free[k]) for k in ('buys','differences','old','common','new')]
        labels=[period,*map(str,raw[:2]),*map(show,raw[2:])]
        assert '| '+' | '.join(labels)+' |' in report


def paths():
    data=np.zeros(2,dtype=[(k,'int64') for k in 'day j nday q o x sell buy debit'.split()])
    data['day']=[100,200]
    data['nday']=[-1,202]
    data['q']=1
    old={k:data.copy() for k in 'TACU'}
    old['T']['sell']=[4,4]
    old['A']['sell']=[4,7]
    old['C']['sell']=[4,3]
    old['U']['sell']=[8,8]
    new={k:b.copy() for k,b in old.items()}
    new['B']=old['A'].copy()
    new['A']=old['T'].copy()
    for k in 'ABC':
        new[k]['sell'][0]=8
    return old,new


def test_separate_reservations():
    old,new=paths()
    old_paths(old,new)
    with pytest.raises(ValueError,match='common reservation only'):
        old_paths(old,dict(new,X=new['U']))


@pytest.mark.parametrize('arm,index,field', [('A',0,'sell'),('B',1,'x'),('B',0,'day'),
                                             ('T',1,'nday'),('C',1,'q'),('U',0,'o')])
def test_changed_book(arm,index,field):
    old,new=paths()
    new[arm][field][index]+=1
    with pytest.raises(ValueError):
        old_paths(old,new)
