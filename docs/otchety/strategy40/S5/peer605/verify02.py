"""One follow-up of the failed period test. S6-05 signed synthetic aggregates only."""
from peer605.sample import run,require,digest,read,HERE
from peer605.matching import matched,Checks
from peer605.finance import compares,risk
from peer605.finance02 import money,grid

STOP='d9b695a56cf1684ccb809bcaa5c0d146fc2ef5140b74d406bb15e6d125c0d450'


def verify(t):
    c=Checks()
    result=matched(t,c)
    require(result['power']['ok']==result['power']['mandatory']==200 and
            result['signs']==dict(answered=301,zero=0,positive=103,stable=301),'matrix support')
    result['calendar']=grid(t,c.close,16)
    print(result['calendar'],flush=True)
    days,rank=money(t,c)
    result['votes']=compares(t,days,rank,c)
    risk(t,days,c)
    result.update(checks=c.n,maximum=str(c.worst))
    print(c.n,c.worst,result['votes'])
    return result


if __name__=='__main__':
    require(digest(read(HERE/'verify01.jsonl'))==STOP,'missing initial stop 188eec201')
    run('verify02',verify,['PLAN02.md','schema01.jsonl','ratios01.jsonl','matching.py','finance.py',
                           'ratios.py','verify.py','verify01.jsonl','finance02.py','verify02.py',
                           'test_calendar_s605.py','test_matching_s605.py'])
