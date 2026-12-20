"""Reconcile partitions of observed decisions, never synthesize IDs or counts of dates."""
from collections import defaultdict
from datetime import date,timedelta
from itertools import product
from math import fsum

from .authorized import verified
from .invariants import Compare, natural, require, same_keys
from .periods import number
from .selection import optional
from .universe import BOOKS,DAY,JOINT,MAIN,PART,arrange

FIELDS = ('n','allowed','selected','filled','wait_n','wait','paid_wait_n','paid_wait',
          'gap','exit_gap','late','same_open','changed','zero_v','unclosed')
DISTINCT=('dates','symbols','fill_dates','fill_names')
LOGS=('wait','paid_wait','gap','exit_gap')
STEPS={'A':('accepted','fell','inside'),'B':('touch','high','close','final','first'),
       'C':('gap','touched','covered','above','back','again','finish')}
AXES=('n','dates','papers')


def weekdays(begin,last):
    return sum((begin+timedelta(days=i)).weekday()<5 for i in range((last-begin).days+1))


COUNTS={'R1':weekdays(date(2015,1,1),date(2018,12,31)),
        'R2':weekdays(date(2019,1,1),date(2021,12,30))}


def required():
    return {(p,s,t) for p,t in product(BOOKS,PART) for s in
            (('NIGHT',) if p=='REF' else ('DAY',) if p in DAY else ('DAY','NIGHT'))}


def reconcile_children(parent,children,check,key):
    require(children,key,'empty group')
    for f in FIELDS:
        if f in LOGS:
            check.close(fsum(number(x[f]) for x in children),number(parent[f]),(key,f))
        else:
            require(sum(natural(x[f]) for x in children)==natural(parent[f]),key,f)
    for f in DISTINCT:
        vals=[natural(x[f]) for x in children]
        require(max(vals)<=natural(parent[f])<=sum(vals),key,'union bound',f)


def session_check(d,check):
    """First reduce by own and state separately. The two projections are not added."""
    by_state,by_own=defaultdict(list),defaultdict(list)
    for key,v in d['execution'].items():
        by_state[key[:4]].append(v)
        by_own[(*key[:3],key[-1])].append(v)
    out={}
    for name,pieces in (('state',by_state),('time',by_own)):
        parents=d[name]
        same_keys(parents,pieces,name)
        sides=defaultdict(list)
        for k,r in parents.items():
            reconcile_children(r,pieces[k],check,(name,k))
            sides[k[:3]].append(r)
        same_keys(sides,required(),(name,'complete sessions'))
        for k,rows in sides.items():
            actual=sum(natural(v['n']) for v in rows)
            expected=17*COUNTS[k[-1]]
            require(actual==expected, name,k,actual,expected)
            v={f:sum(natural(x[f]) for x in rows) for f in FIELDS if f not in LOGS}
            text='/'.join(k)
            if name=='state':
                out[text]=v
            else:
                require(v==out[text],k,'state vs execution vs time')
    return out


def sequence(p):
    return ('all','ready',*STEPS.get(p.removeprefix('E_'),('rule',)),
            'right','free','submitted','buy','sold','prompt')


def widths(rows,check):
    expected=((*pair,stage) for pair in product((*DAY,*JOINT),PART) for stage in sequence(pair[0]))
    same_keys(rows,expected,'funnels')
    out={}
    for path,period in product((*DAY,*JOINT),PART):
        base=(COUNTS[period]*17,COUNTS[period],17)
        previous=base
        steps={}
        for stage in sequence(path):
            key=path,period,stage
            row=rows[key]
            values=tuple(natural(row[f]) for f in AXES)
            require(values==base if stage=='all' else True,key,'all')
            require(max(values[1:])<=values[0]<=values[1]*values[2],key,'distinct bounds')
            for i,f in enumerate(AXES):
                require(values[i]<=previous[i],key,f,'not nested')
                for prefix,den in [('share',previous[i]),('base',base[i])]:
                    expected=values[i]/den if den else None
                    check.optional(optional(number,row[prefix+'_'+f]),expected,(key,f,prefix))
            steps[stage]=values
            previous=values
        if path[-1] in MAIN and path.removeprefix('E_') in MAIN:
            out[path+'/'+period]=steps
    return out


def supplemental(data,files,rows,headers):
    d=arrange(verified(data,files,rows,headers))
    check=Compare()
    totals=session_check(d,check)
    funnel=widths(d['funnel'],check)
    # BZ and B both include the final position. In BZ outside B the first break was earlier.
    for key,row in d['boundaries'].items():
        if key[0].removeprefix('E_')=='B' and key[1].removeprefix('E_')=='BZ' and (
                key[3]=='right' and key[5]=='j8'):
            require(natural(row['buys'])==0 and number(row['mass'])==0,key,'late first break')
    return dict(sessions=totals,counts=COUNTS,funnel=funnel,checks=check.count,
                max_error=check.largest,where=check.where)
