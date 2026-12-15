"""Section 20. Every condition has a status. One vote per scheduled block."""
from selection import CONTRASTS
from collections import defaultdict

PRIMARY={'A':['A/U'],'B':['A/Bbar','I/Ibar'],'C':['C/R']}


def evaluate(branch,block,names,gate,scores):
    external='Q' not in block
    tags=dict(branch=branch,block=block,h=22)
    result=[]
    if scores:
        totals,local,_=scores
    for mechanism,rules in PRIMARY.items():
        required=rules if mechanism!='C' else CONTRASTS[-3:]
        available=bool(scores) and gate['cold']=='ready'
        flags=[]
        def add(key,allowed,value=None,condition=False):
            status='unavailable' if not allowed else 'pass' if condition else 'fail'
            flags.append(status)
            result.append(dict(**tags,mechanism=mechanism,test=key,value=value,status=status))
        if mechanism=='C':
            available=available and gate['status']=='split'
            add('split',available,gate['status'],available)
        for rule in required:
            total=totals[rule] if scores else {}
            changed=total.get('changed',0)
            ok=available and changed>0
            add('change_'+rule,ok,changed,changed>0)
            add('gain_'+rule,ok,total.get('m17'),ok and total['m17']>0)
            if mechanism=='A':
                for field in ['K','J']:
                    add('part_'+field,ok,total.get(field),ok and total[field]>0)
            if external and mechanism in ('A','B'):
                add('within_'+rule,ok,total.get('within'),ok and total['within']>0)
            if mechanism=='C' and rule!='C/R':
                count=sum(local[rule,i]['changed'] and local[rule,i]['m17']>0 for i in names) if scores else 0
                add('affected_wins_'+rule,ok,count,count>0)
        if external:
            matching=[i for i in names if scores and all(local[r,i]['changed'] for r in rules)]
            winners=[i for i in matching if all(local[r,i]['m17']>0 for r in rules)]
            add('names',available and len(matching)>=9,len(winners),len(winners)>=9)
        status='unavailable' if 'unavailable' in flags else 'fail' if 'fail' in flags else 'pass'
        result.append(dict(**tags,mechanism=mechanism,test='block',value=None,status=status))
    return result


def summarize(decisions):
    summary=[]
    for mech in PRIMARY:
        statuses=[]
        for branch,threshold in [('E2016',3),('E2018',9)]:
            tests=[r for r in decisions if r['branch']==branch and r['mechanism']==mech and r['test']=='block']
            internal=[r['status'] for r in tests if 'Q' in r['block']]
            ext,=[r['status'] for r in tests if 'Q' not in r['block']]
            assert len(internal)==threshold*4//3
            wins=internal.count('pass')
            n=len(internal)-internal.count('unavailable')
            status='unavailable' if n<threshold else 'pass' if wins>=threshold else 'fail'
            statuses.extend([ext,status])
            for label,v in [('wins',wins),('available',n)]:
                summary.append(dict(branch=branch,block='internal',h=22,mechanism=mech,test=label,
                                    value=v,status=status))
        summary.append(dict(branch='both',block='all',h=22,mechanism=mech,test='admission',
                            value=int(all(s=='pass' for s in statuses)),
                            status='pass' if all(s=='pass' for s in statuses) else
                            'fail' if 'fail' in statuses else 'unavailable'))
    return summary
