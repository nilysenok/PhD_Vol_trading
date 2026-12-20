import json
import pytest
import audit_extend349 as a


@pytest.mark.parametrize('n', [339,349])
def test_totals(n):
    assert sum(3+len(a.labels(i)) for i in range(330,n+1))+4628==a.CLOSE[n]
    assert all(330<=start<=end<=n for start,end in a.PARTS[n])


def test_calendar():
    data=dict(coverage={h:dict(series=[0]*n,affected=[False]*n)
                        for h,n in (('h1',48),('h2',36))},
              trading_delta_pp=dict(main=dict(h1=0,h2=0)))
    assert list(map(len,a.check_path(data)))==[48,36]
    data['coverage']['h2']['series'][-1]=1
    with pytest.raises(ValueError,match='mask'):
        a.check_path(data)
    data['coverage']['h2']['affected'][-1]=True
    with pytest.raises(ValueError,match='total'):
        a.check_path(data)


def test_added_timing_slot():
    assert a.labels(345)==a.labels(344)+['A_main_signal_to_reentry']
    assert a.labels(346)==a.labels(344)
    assert 4628+sum(len(a.labels(n))+3 for n in range(330,346))==5127
    with pytest.raises(ValueError,match='timing'):
        a.signed(lambda key:b'{}',345)


@pytest.mark.parametrize('mutate', ['','slot','mix','start','terminal'])
def test_accounting(mutate):
    previews=a.labels(338)
    assert previews[-3:]==['mix_DG','mix_EI','mix_FJ']
    if mutate=='slot':
        previews[-2]=previews[-1]
    d=dict(number=338,attempt='01',family='internal',role='S3_development',
           spec={},previews=previews,ordinary=list('ABC'))
    view='views338_01.json'
    raw=json.dumps(d).encode()
    pins={view:a.HASH(raw),'PLAN.csv':a.PLANS[a.S3],
          'mix7.py':a.MIX if mutate!='mix' else 'moved'}
    start=dict(event='START',number=338,attempt='02' if mutate=='start' else '01',
               external=d,files=pins)
    end=dict(event='STOP' if mutate=='terminal' else 'COMPLETE',result=a.HASH(b'proof'))
    mock={view:raw,'log338.jsonl':(json.dumps(start)+'\n'+json.dumps(end)).encode(),
          'out338.json':b'proof'}
    def read(name,pin=None):
        data=mock[name[len(a.S3):]]
        assert pin is None or pin==a.HASH(data)
        return data
    if mutate:
        with pytest.raises(ValueError):
            a.signed(read,338)
    else:
        assert a.signed(read,338)==(b'proof',30)
