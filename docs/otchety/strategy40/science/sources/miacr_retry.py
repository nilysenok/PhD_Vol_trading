"""Repeat exactly the predefined design. Report print precision separately."""
from collections import defaultdict
from itertools import combinations
import miacr_check as a
from miacr_check import Q,need,write,read,HERE,digest,spread,date,json
from miacr_print import STOP
DIAG='f1ab4235c125d4b52062034b9d7ef750b01bccb0b4c24cefabae4243dcb55874'


def rounded(x):
    y=abs(100*x)+Q(1,2)
    return (1 if x>=0 else -1)*(y.numerator//y.denominator)


def ties(x):
    return x is not None and (100*x).denominator==2


def printed(rows):
    exact=blank=edge=0
    for d,columns in a.PRINTED.items():
        for x,y in zip(rows[date.fromisoformat(d)][:3],columns):
            if None in (x,y):
                need(x is y,'absent printed')
                blank+=1
                continue
            diff=abs(x*100-y)
            need(diff<=Q(1,2),'outside printed interval')
            edge+=diff==Q(1,2)
            exact+=diff==0
    return dict(interval=9,exact=exact,blank=blank,ties=edge)


def same_print(rows,anchor=None,drop=False):
    groups=defaultdict(list)
    for d,x in rows.items():
        if None in x[:3] or (anchor is not None and d not in anchor):
            continue
        if drop and any(map(ties,x[:3])):
            continue
        key=(rounded(x[0]),rounded(x[1]))
        if anchor is not None:
            key+=(anchor[d][0],)
        groups[key].append(d)
    m=n=0
    dates=set()
    for seq in groups.values():
        for u,v in combinations(seq,2):
            m+=1
            if min(abs(spread(rows[u])-spread(rows[v])),abs(rows[u][2]-rows[v][2])*100)>2:
                n+=1
                dates.update((u,v))
    return dict(equal=m,distinct=n,days=len(dates))


def main():
    names=['MIACR_RETRY.md','miacr_retry.py','test_miacr_retry.py','miacr_print.py',
           'MIACR_CHECK.md','miacr_check.py','test_miacr_check.py','ruonia_check.py',
           'deposit_check.py','cbr_fx.py','bank_shape.py']
    pins=lambda:{k:digest(read(HERE/k)) for k in names}
    code=pins()
    with (HERE/'miacr_check_02.jsonl').open('x') as out:
        write(out,'START',code=code,receipt=a.RECEIPT,ruonia=a.PIN,prior=STOP,diagnostic=DIAG)
        try:
            old=list(map(json.loads,read(HERE/'miacr_check_01.jsonl',STOP).splitlines()))
            need(old[-1]['event']=='STOP' and old[0]['code'].items()<=code.items(),'previous')
            need(json.loads(read(HERE/'miacr_print_01.jsonl',DIAG).splitlines()[-1])['cells']==9,'scope')
            rows,anchor=a.sources(out)
            cells=printed(rows)
            for tag in ('R1','R2'):
                part={d:r for d,r in rows.items() if (d.year<=2018)==(tag=='R1')}
                write(out,'PART',part=tag,**a.measure(part,anchor))
                for drop in (False,True):
                    write(out,'DISPLAY',part=tag,exclude_halfway=drop,
                          ties=[sum(ties(x[k]) for x in part.values()) for k in range(3)],
                          group=same_print(part,None,drop),expanded=same_print(part,anchor,drop))
            need(pins()==code,'changed script')
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,reason=str(e)[:128])
            raise
        write(out,'PASS',printed=cells,dates=len(rows),files=9)


if __name__=='__main__':
    main()
