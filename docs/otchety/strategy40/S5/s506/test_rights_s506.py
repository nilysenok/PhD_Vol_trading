from datetime import timedelta

from candidate.path import Opening
from conditional.schedule05 import address
from s506.rights import clear,request
from s506.test_calendar_s506 import D,event


def outcome(slots,night=False,bans=(),future=(),until=None):
    own={address(D,i):Opening(i in bans) for i in slots}
    own.update({t:Opening(False) for t in future})
    close=until or max(own)+timedelta(minutes=10)
    a,b=[clear(own,[D],[D] if night else [],close,r) for r in [True,False]]
    assert a==b
    return [v for k,v in a]


def test_clocks():
    assert request(D,True)==request(D,False)
    r=request(D,True)
    assert (r.known,r.target,r.due)==(address(D,13),address(D,14),address(D,45))
    assert outcome((12,14,45))[0].reason=='CLOSED'
    assert outcome((12,13,15,45))[0].reason=='EXPIRED'
    assert outcome((12,))[0].reason=='PENDING'
    assert outcome((12,14))[0].reason=='CENSORED'
    assert outcome((12,14,46))[0].reason=='LATE_EXIT'
    assert outcome((12,14),future=[address(D+timedelta(days=1),1)])[0].reason=='FORCED_OVERNIGHT'


def test_bans_and_known_time():
    assert 'B' not in event(3,blocked=[address(D,12)]).decisions
    assert 'B' in event(3,blocked=[address(D,14)]).decisions
    assert outcome((12,13,14,45),bans=(14,))[0].reason=='BAN'
    assert outcome((12,13,14,45),bans=(13,))[0].reason=='CLOSED'


def test_preserved_evening():
    day,night=outcome((12,14,47,51),True)
    assert day.exit==address(D,47) and night.entry==address(D,51)
    day,=outcome((12,14,48,51))
    assert day.exit==address(D,48)
    # Isolate event priority with a hypothetical right. 47 is absent, so no C118 signal here.
    day,night=outcome((12,14,48,51),True)
    assert night.reason=='OCCUPIED' and day.exit==address(D,48)
    _,night=outcome((12,14,47,54),True)
    assert night.entry==address(D,54)


def test_same_event_and_night_lock():
    day2=D+timedelta(days=1)
    own={address(d,k):Opening(False) for d,k in [(D,47),(D,51),(day2,13),(day2,14),
                                                  (day2,47),(day2,51)]}
    result=[]
    for role in [True,False]:
        out=clear(own,[day2],[D,day2],address(day2,54),role)
        result.append(out)
        assert [x.reason for q,x in out]==['LATE_EXIT','OCCUPIED','NIGHT_LOCK']
        assert out[0][1].exit==out[1][0].known
    assert result[0]==result[1]
