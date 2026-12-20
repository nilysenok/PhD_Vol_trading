"""One independent aggregate-only reconciliation for the S6 synthetic matrix."""
from peer605.sample import run,require
from peer605.matching import matched,Checks
from peer605.finance import money,compares,risk


def verify(t):
    c=Checks()
    result=matched(t,c)
    require(result['power']['ok']==result['power']['mandatory']==200 and
            result['signs']==dict(answered=301,zero=0,positive=103,stable=301),'matrix support')
    print(result,flush=True)
    days,rank=money(t,c)
    result['votes']=compares(t,days,rank,c)
    risk(t,days,c)
    result.update(checks=c.n,maximum=str(c.worst))
    print(c.n,c.worst,result['votes'])
    return result


if __name__=='__main__':
    run('verify01',verify,['schema01.jsonl','ratios01.jsonl','matching.py','finance.py',
                           'ratios.py','verify.py','test_matching_s605.py'])
