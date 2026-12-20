"""Money comparisons for all 56 rows. Only the 38 primary rows are assigned statuses."""
from peer605.sample import run,require,digest,read,HERE
from peer605.matching import matched,Checks
from peer605.finance import risk
from peer605.pair_diag import check_pairs
from peer605.matching import key,PRIMARY,NAMES
from collections import Counter
from decimal import Decimal as D
from peer605.finance02 import money,grid

STOP='d9b695a56cf1684ccb809bcaa5c0d146fc2ef5140b74d406bb15e6d125c0d450'


def compares(t,days,rank,check):
    close=check.close
    pairs={key(r):r for r in t['pairs']}
    require(len(pairs)==56 and PRIMARY<=pairs.keys(),'required comparisons')
    part_rank={}
    votes=Counter()
    for (a,b,p),r in pairs.items():
        comp=[q for q in t['composition'] if key(q)==(a,b,p)]
        require(len(comp)==5 and {v['group'] for v in comp}=={'carry','rank','common','only_a','only_b'},
                'composition groups')
        for metric in ('net','X','K'):
            x,y=D(r[metric+'_a']),D(r[metric+'_b'])
            close(x-y,r['delta_'+metric],'cash delta '+metric)
            if metric!='X':
                close(x-y,sum(D(c[metric]) for c in comp),'components '+metric)
            for name,val in ((a,x),(b,y)):
                if metric=='K':
                    close(val,part_rank.setdefault((name,p),val),'K in same part')
                else:
                    close(val,D(days[name,'part',p]['net' if metric=='net' else 'xs'])*100/17,'cash '+metric)
            if metric!='net' and (a,b,p) in PRIMARY:
                require(r['pass_'+metric]==('PASS' if x>y else 'REJECT'),'money sign '+metric)
                votes[metric+'_'+r['pass_'+metric]]+=1
        if p=='R1':
            for pct in ('1','5','10'):
                z=[v for v in t['V'] if (NAMES[int(v['a'])],NAMES[int(v['b'])],v['p'])==(a,b,pct)]
                require(len(z)==5,'V groups')
                for side,name in zip('ab',(a,b)):
                    for field,target in [('net',days[name,'all','R']['net']),('k',rank[name,pct]['k'])]:
                        close(sum(D(v[field+'_'+side]) for v in z),target,'V '+field)
                    close(sum(int(v['out_'+side])+int(v['both']) for v in z),rank[name,pct]['removed'],'V count')
    require(sum(votes.values())==76,'money tests')
    return dict(votes)


def verify(t):
    c=Checks()
    statuses=check_pairs(t['pairs'])
    require(not statuses['disagreements'] and D(statuses['worst'])<=D('2e-12'),'unresolved signs')
    result=matched(t,c)
    result['statuses']=statuses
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
    require(digest(read(HERE/'verify02.jsonl'))=='a5d573fe406c66339ff82ed1588c56573da5bed9ecfc26fe96f599c865335e36','stop 02')
    require(digest(read(HERE/'pair_diag01.jsonl'))=='2b3d3dd67eef7b5019ac56bcb58985d5950a7b72c24e8bd1ea47ee16269efda5','pair audit')
    run('verify03',verify,['verify02.jsonl','pair_diag01.jsonl','pair_diag.py','verify03.py',
                          'test_diagnostic_s605.py','PLAN02.md','schema01.jsonl','ratios01.jsonl','matching.py','finance.py',
                           'ratios.py','verify.py','verify01.jsonl','finance02.py','verify02.py',
                           'test_calendar_s605.py','test_matching_s605.py'])
