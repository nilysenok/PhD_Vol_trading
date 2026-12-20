"""Only fabricated prices and small aggregates. No data folders."""
import pytest

from audit_sale604 import analysis, threshold, D


def examples():
    routes=['REF','Q','LO','HI','ZB','BOX','E_Q']
    for k in 'ABC':
        routes.extend([k,'H'+k,'E_'+k,'E_H'+k])
    priority,days,pairs,delta=[],[],[],[]
    for k in routes:
        full=k=='REF' or k.startswith('E_')
        day=k!='REF'
        better=k in ['A','B','C','E_A','E_B','E_C']
        gain=int(full)*17-int(day)*3+int(better)
        days.append(dict(p=k,key='R',field='all',net=gain,buy=int(full)+int(day)))
        for s,keep,cash in [('DAY',day,-3+int(better)),('NIGHT',full,17)]:
            if keep:
                priority.append(dict(path=k,part='R1',session=s,filled=1,hold=cash,
                                     delay=0,dividends=0,commission=0,over6=0,unclosed=0))
    for k in 'ABC':
        for t in ('R1','R2'):
            pairs.append(dict(a='E_'+k,b='REF',part=t,delta_net=-D(100)/17))
            for p in ('','E_'):
                for s in ('earlier','no_signal'):
                    accept=int(s=='earlier')
                    delta.append(dict(a=p+k,b=p+'H'+k,part=t,status=s,n=1,triggered=accept,
                                      observed=str(bool(accept)),hold=accept*D('.5'),delay=0,
                                      dividends=0,commission=0,hold_passive=0,delay_passive=0,
                                      dividends_passive=0,commission_passive=0))
    return dict(priority=priority,days=days,pairs=pairs,acceleration=delta)


def test_basis():
    for r in analysis(examples()).values():
        assert (r['changed'],r['required'],r['observed'],r['gap'])==(2,15000,5000,10000)
    assert threshold(D('2'),D('1'),D('0.9'),100)==(100,-10,110)
    with pytest.raises(ValueError):
        threshold(D(1),D(1),D(1),0)


@pytest.mark.parametrize('name,index,field',[
    ('priority',0,'filled'),('priority',1,'hold'),('priority',0,'over6'),
    ('priority',0,'unclosed'),('days',0,'net'),('acceleration',1,'hold'),
    ('acceleration',0,'triggered'),('pairs',0,'delta_net')])
def test_corrupt(name,index,field):
    rows=examples()
    rows[name][index][field]+=1
    with pytest.raises(ValueError):
        analysis(rows)


def test_duplicate():
    rows=examples()
    rows['acceleration'].append(rows['acceleration'][0])
    with pytest.raises(ValueError):
        analysis(rows)
