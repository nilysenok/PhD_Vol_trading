"""Aggregate only complete, already saved conditional clocks. No price input."""
from collections import Counter,defaultdict
from itertools import product
from math import fsum
import pandas as pd
from candidate.agreement import part,positions
from capital05_money import WEIGHT
from r05_adapter import require
from s504.schema import SLOTS,DAY
from s504.engine import WITNESS


def windows(context):
    fields=WITNESS[2:]
    bins=defaultdict(list)
    for row in context.itertuples():
        found=False
        for t in SLOTS:
            flag=getattr(row,'w'+str(t))
            require(flag in ('MISSING','NO_BREAK','Q'),'window outcome')
            if flag=='Q':
                if found:
                    flag='LATER_Q'
                else:
                    require(row.t==t,'wrong selected window')
                    found=True
            bins[part(row.date),t,flag].append((row.date,row.ticker,
                       *(getattr(row,k) if t==16 else False for k in fields),
                       row.zero if row.t==t else 0))
        require(found==bool(row.t),'missing first')
    out=[]
    for (r,t,k),z in sorted(bins.items()):
        diffs={'day_'+field:sum(q[i+2] for q in z) for i,field in enumerate(fields)}
        out.append(dict(part=r,t=t,state=k,n=len(z),dates=len({q[0] for q in z}),
                        tickers=len({q[1] for q in z}),zero_windows=sum(bool(q[-1]) for q in z),
                        zero_bars=sum(bin(q[-1]).count('1') for q in z),**diffs))
    require(sum(o['n'] for o in out)==62084==len(context)*2,'window count')
    return pd.DataFrame(out)


def integrate(kept,traces):
    """Complete Q and night prefixes force previous sales before either decision."""
    from s504.prefix import compare
    rows=[]
    for k in DAY:
        both=kept['E_'+k]['requests']
        for route,flag in ((k,False),('E_REF',True)):
            pure=kept[route]['requests']
            same=both[both.night==flag]
            def ordered(df):
                require(not df.duplicated(['ticker','known']).any(),'duplicate decisions')
                return df.sort_values(['ticker','known']).reset_index(drop=True)
            pd.testing.assert_frame_equal(ordered(pure),ordered(same),check_exact=True,check_dtype=False)
        day,night=traces[k].proof,traces['E_REF'].proof
        require(not day.keys()&night.keys(),'double fill')
        match=compare({**day,**night},traces['E_'+k].proof,True)
        num,den=match.pop('sum_delta')
        rows.append(dict(book=k,num=num,den=den,**match))
    return pd.DataFrame(rows)


def category(item):
    f=item.facts
    yes={k for k,q in item.decisions.items() if q.status=='ELIGIBLE'}
    require('Q' in yes and (('T' in yes)==bool(f.band)),'Q/T')
    if not f.band:
        require(yes=={'Q'},'low ATR')
        return 'BELOW_T','BELOW_T','BELOW_T'
    if f.n<12:
        a='PANEL'
    elif f.same1==f.n*(f.n-1)//2:
        a='ZERO_BOTH' if f.same2==f.same1 else 'ZERO_FIRST'
    elif f.same2==f.n*(f.n-1)//2:
        a='ZERO_SECOND'
    else:
        a='NARROWER' if f.shrink>0 else 'WIDER' if f.shrink<0 else 'SAME'
    require(('A' in yes)==(a in ('NARROWER','ZERO_SECOND')),'A structure')
    b='NO_SWING' if not f.up1 or not f.down1 else ''.join('1' if k in yes else '0'
                                                           for k in ('BI','BN','BA'))
    require(('B' in yes)==(b=='111'),'B structure')
    if 'CH' not in yes:
        c=item.decisions['CH'].status
    elif f.lift<0:
        c='LOWER'
    elif f.lift==0:
        c='SAME_LOW'
    elif f.wider>0:
        c='INSIDE'
    else:
        c='SAME_WIDTH' if f.wider==0 else 'NARROWER'
    require(('C' in yes)==(c=='INSIDE'),'C structure')
    return a,b,c


def diagnostics(signals,kept):
    records=[]
    flags=Counter()
    bins=defaultdict(list)
    requests={k:positions(v)[0] for k,v in kept.items()}
    for (day,p),item in signals.items():
        d=day.isoformat()
        f=item.facts
        ident=p,d,False
        if not f.t:
            require(all(ident not in requests[k] for k in requests),'orphan order')
            continue
        r=part(d)
        yes={k for k,q in item.decisions.items() if q.status=='ELIGIBLE'}
        a,b,c=category(item)
        counts=lambda v:bin(v).count('1')
        pairs=f.n*(f.n-1)//2
        info=dict(n=1,g1=f.g1 if pairs else None,g2=f.g2 if pairs else None,
                  members=f.n,left=counts(f.m1&f.m8),right=counts(f.m8&f.m15),
                  missing=int(f.mask!=f.continuous),pairs=pairs,same1=f.same1,same2=f.same2,
                  flat1=f.flat1,flat2=f.flat2,p1=f.p1,n1=f.n1,p2=f.p2,n2=f.n2,
                  up1=f.up1,up2=f.up2,down1=f.down1,down2=f.down2,
                  w1=f.w1,w2=f.w2,h=f.h,l=f.l,atr=f.a,depth=f.d,
                  mismatch=int(min(counts(f.m1&f.m8),counts(f.m8&f.m15))>=12>f.n))
        for k,tag in zip('ABC',(a,b,c)):
            bins[r,f.t,k,tag,k in yes,f.mask!=f.continuous if k=='A' else False,
                 f.grid if k=='C' else ''].append((d,p,info))
        for prefix in ('','E_'):
            actual=set()
            for k in DAY:
                order,fill=requests[prefix+k].get(ident,(None,None))
                require((order is not None)==(k in yes),'wrong request')
                if fill:
                    actual.add(k)
                if k in ('Q','T') and order:
                    closed=int(fill and pd.notna(fill.vyhod) or False)
                    records.append((prefix+k,r,f.t,order.result,f.band,d,p,f.a,f.d,int(bool(fill)),
                                    closed,float(fill.rezultat) if fill else 0.))
            def mark(group):
                return ''.join('1' if x in group else '0' for x in 'ABC')
            if 'T' in yes:
                flags[prefix,r,f.t,'SIGNAL',mark(yes)]+=1
            if 'T' in actual:
                flags[prefix,r,f.t,'FILLED',mark(actual)]+=1
    columns='part t branch state accepted partial grid dates tickers'.split()
    output=[]
    names=('n g1 g2 members left right missing pairs same1 same2 flat1 flat2 p1 n1 p2 n2 '
           'up1 up2 down1 down2 w1 w2 h l atr depth mismatch').split()
    for key,items in sorted(bins.items()):
        rec=[*key,len({q[0] for q in items}),len({q[1] for q in items})]
        for col in names:
            vals=[x[2][col] for x in items if x[2][col] is not None]
            rec.append(fsum(vals) if vals else None)
        output.append(rec)
    shapes=pd.DataFrame(output,columns=columns+names)
    choices=[]
    for base in product(('','E_'),('R1','R2'),SLOTS,('SIGNAL','FILLED')):
        for v in range(8):
            code=f'{v:03b}'
            choices.append((*base,code,flags[(*base,code)]))
    states=pd.DataFrame(choices,columns=['prefix','part','t','stage','bits','n'])
    data=pd.DataFrame(records,columns='book part t result band date ticker a d bought closed amount'.split())
    grouped=[]
    for key,x in data.groupby(['book','part','t','result','band']):
        n=int(x.bought.sum())
        closed=int(x.closed.sum())
        net=fsum(x.amount)
        fee=WEIGHT*(n+closed)*.0005
        grouped.append((*key,len(x),x.date.nunique(),x.ticker.nunique(),n,closed,fsum(x.a),fsum(x.d),
                        net/17,fee/17,10000*net/(n*WEIGHT) if n else None,
                        10000*(net+fee)/(n*WEIGHT) if n else None))
    entries=pd.DataFrame(grouped,columns=('book part t result band n dates tickers bought closed a d '
                                           'net fee net_bp gross_bp').split())
    return dict(shapes=shapes,states=states,amplitude=entries)
