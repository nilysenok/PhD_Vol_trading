"""B. Unattainable references on frozen executed trades, never trading signals."""
import argparse
from contextlib import nullcontext
import io
import math
from pathlib import Path
import pandas as pd
from revision_market_author_book import frame,equal,iso,RANGE
from revision_market_author_io import ROUNDS,IDS,need,Publish,archives,code,read,parse

PAIRS = [(2,0),(3,1),(4,0),(5,1),(6,0),(7,1),(8,0),(9,0),(10,1),(11,1),(8,9),(10,11)]
PCTS = (1,5,10)
KEYS = dict(U='i t entry',S='i p',V='a b p kind',W='a b side state',C='i period',O='i t entry')


def concentration(i,t):
    result,summary = [],[]
    n = len(t)
    limits = [min(n,max(1,round(n*f))) for f in (.01,.05,.10)]
    ordered = list(t.sort_values(['net','entry','t'],ascending=[False,True,True]).itertuples())
    positive = math.fsum(r.net for r in ordered if r.net>0)
    missing = sum(pd.isna(r.exit) for r in ordered)
    for rank,r in enumerate(ordered,1):
        need((rank<=limits[1])==r.w5,'wrong W5 selection',i,r.t,r.entry)
        result.append((i,r.t,r.entry,rank,*(int(rank<=lim) for lim in limits)))
    for p,m in zip(PCTS,limits):
        top = math.fsum(r.net for r in ordered[:m])
        k = math.fsum(r.net for r in ordered[m:])
        summary.append((i,p,n,m,missing,sum(pd.isna(r.exit) for r in ordered[:m]),top,k,
                        positive,top/positive if positive>0 else None))
    return frame(result,'i t entry rank top1 top5 top10'),frame(summary,'i p n removed open open_removed top k positive share')


def commissions(i,d):
    result = []
    for period in ['R']+list(map(str,range(2015,2022))):
        x = d if period=='R' else d[d.d.str.startswith(period)]
        net,rf,u,fee,xs = (math.fsum(x[k]) for k in ('net','rf','u','fee','xs'))
        limit = (xs+fee)/u if u else None
        equal(net-rf,xs,'excess')
        if u:
            equal((limit-.0005)*u,xs,'fee identity')
        result.append((i,period,net,net+fee,rf,u,fee,xs,limit))
    return frame(result,'i period net gross rf u fee xs limit')


def openings(i,t,f,bars):
    paths = {k:v.set_index('vremya') for k,v in bars.groupby('ticker')}
    buys = {(r.t,r.entry):r for r in f.itertuples() if r.status=='filled'}
    out = []
    for r in t.itertuples():
        e = buys.pop((r.t,r.entry))
        shift = e.wait+e.fill
        if pd.isna(r.exit):
            out.append((i,r.t,r.entry,shift,None,None,None,None,None))
            continue
        tape = paths[r.t]
        first,last = (tape.index.get_loc(pd.Timestamp(s)) for s in (r.entry,r.exit))
        need(last>first,'empty interval')
        own = tape.iloc[first:last+1]
        need((own.position.iloc[:-1]==1.).all() and own.position.iloc[-1]==0.,'position mismatch')
        prev = float(own.close.iat[0])
        value = -.0005+math.log(prev/float(own.open.iat[0]))
        best = -math.inf
        for j,b in enumerate(own.iloc[1:].itertuples(),1):
            v = value+(math.log(b.open/prev)+.87*b.div)
            money = v-.0005
            if money>best:
                best,at = money,iso(b.Index)
            if first+j<last:
                prev = b.close
                value = v+math.log(prev/b.open)
        equal(money,r.net,'sale identity')
        need((money>0)==(r.net>0) and (money<0)==(r.net<0),'sale sign')
        out.append((i,r.t,r.entry,shift,last-first,at,best,money,best-money))
    need(not buys,'orphan purchases')
    return frame(out,'i t entry shift n at best last gain').astype({'n':'Int64'})


def actions(i,t,f,u):
    signals = {(r.t,r.signal):r for r in f.itertuples()}
    fired = {(r.t,r.entry):r for r in signals.values() if r.status=='filled'}
    rank = {(r.t,r.entry):(r.top1,r.top5,r.top10) for r in u.itertuples()}
    by_date = {}
    for r in t.itertuples():
        key = (r.t,r.entry[:10])
        need(key not in by_date,'same date reentry',i)
        by_date[key] = r,fired[r.t,r.entry],rank[r.t,r.entry]
    return by_date,signals


def classify(a,b,l,r):
    if not l or not r:
        return 'only_a' if l else 'only_b'
    left,right = l[0],r[0]
    if left.entry!=right.entry:
        return 'entry' if (a,b)!=(10,11) else f'entry_{l[1].route}_{r[1].route}'
    if left.exit==right.exit or (pd.isna(left.exit) and pd.isna(right.exit)):
        equal(left.net,right.net,'same net')
        return 'same'
    return 'exit'


def contrast(a,b,groups):
    (left,lf),(right,rf) = groups[a],groups[b]
    by_kind = {k:[] for k in ['same','exit','only_a','only_b']+(
        ['entry_'+p+'_'+q for p in ('day','night') for q in ('day','night')] if (a,b)==(10,11)
        else ['entry'])}
    by_state = {(side,state):[] for side in ('a','b') for state in ('blocked','none','other')}
    for k in sorted(left.keys()|right.keys()):
        l,r = left.get(k),right.get(k)
        label = classify(a,b,l,r)
        by_kind[label].append((l,r))
        if a in (2,3) and label.startswith('only_'):
            own,foreign = (l,rf) if l else (r,lf)
            sig = foreign.get((k[0],own[1].signal))
            cause = 'none' if sig is None else 'blocked' if sig.reason in (
                'blocked','occupied_or_closed_day') else 'other'
            by_state[label[-1],cause].append(own)
    pairs,states = [],[]
    for idx,p in enumerate(PCTS):
        subtotal = []
        for kind,values in by_kind.items():
            totals = [math.fsum(row[s][0].net for row in values if row[s] and
                      (not remove or not row[s][2][idx])) for remove in (False,True) for s in (0,1)]
            flags = [tuple(int(bool(z and z[2][idx])) for z in row) for row in values]
            counts = [flags.count(item) for item in ((1,0),(0,1),(1,1))]
            subtotal.append((a,b,p,kind,len(values),*totals,*counts))
        for side,book in enumerate((left,right)):
            equal(math.fsum(row[5+side] for row in subtotal),math.fsum(z[0].net for z in book.values()),'net pair')
            equal(math.fsum(row[7+side] for row in subtotal),
                  math.fsum(z[0].net for z in book.values() if not z[2][idx]),'k pair')
            need(sum(row[9+side]+row[11] for row in subtotal)==sum(z[2][idx] for z in book.values()),'top pair')
        pairs.extend(subtotal)
    if a in (2,3):
        for (side,status),orders in by_state.items():
            states.append((a,b,side,status,len(orders),math.fsum(z[0].net for z in orders),
                           math.fsum(z[0].net for z in orders if not z[2][1])))
    return pairs,states


def compute(D,T,F,get,ref,unit):
    parts = {k:[] for k in 'USCO'}
    groups,v,w,available = {},[],[],{}
    for i in RANGE:
        t,f = T[T.i==i],F[F.i==i]
        with unit('B1/'+str(i)):
            u,s = concentration(i,t)
            groups[i] = actions(i,t,f,u)
            parts['U'].append(u)
            parts['S'].append(s)
        with unit('B2/'+str(i)):
            parts['C'].append(commissions(i,D[D.i==i]))
        with unit('B3/'+str(i)):
            parts['O'].append(openings(i,t,f,get(i)))
    for a,b in PAIRS:
        tag = f'{a}/{b}'
        with unit('pair/'+tag):
            ok = a<4 or b>1 or ref[IDS[a][1:4]+':S'+str(5+b)]
            available[tag] = 'available' if ok else 'unavailable'
            if ok:
                vs,ws = contrast(a,b,groups)
                v.extend(vs)
                w.extend(ws)
    frames = {k:pd.concat(rows,ignore_index=True) for k,rows in parts.items()}
    frames['V'] = frame(v,'a b p kind n net_a net_b k_a k_b out_a out_b both')
    frames['W'] = frame(w,'a b side state n net k5')
    return {k:b.sort_values(KEYS[k].split()).reset_index(drop=True) for k,b in frames.items()},available


def derive(D,T,F,positions,ref):
    return compute(D,T,F,positions.__getitem__,ref,lambda u:nullcontext())[0]


def run(out,source,pin,comparison,compare_sha):
    units = ['meta'+str(n) for n in ROUNDS]+[f'B{k}/{i}' for i in RANGE for k in (1,2,3)]
    pub = Publish(out,units+[f'pair/{a}/{b}' for a,b in PAIRS])
    with pub.unit('run'):
        code(pub,'B')
        src = Path(source).absolute()
        agreement = Path(comparison).absolute()
        approved = parse(read(agreement.parent,agreement.name,compare_sha))
        need(approved['status']=='PASS' and approved['author_sha256']==pin,'missing matched A')
        need(isinstance(approved.get('check_sha256'),str) and len(approved['check_sha256'])==64
             and all(x in '0123456789abcdef' for x in approved['check_sha256']),'missing second check')
        parent = parse(read(src,'manifest.json',pin))
        need(parent['stage']=='A' and parent['role']=='author' and parent['ids']==IDS,'A binding')
        pub.inputs['market_A_manifest'] = pin
        pub.inputs['market_A_compare'] = compare_sha
        tables = {}
        for k in 'DTF':
            name = k+'.parquet'
            digest = parent['sha256'][name]
            tables[k] = pd.read_parquet(io.BytesIO(read(src,name,digest)))
            pub.inputs[name] = digest
        roots = archives(pub)
        def get(i):
            z = roots[int(IDS[i][1:4])].tables(i,True)['positions']
            for key,digest in pub.inputs.items():
                if key.startswith('data/'):
                    need(parent['inputs'][key]==digest,'foreign source')
            return z
        frames,available = compute(**tables,get=get,ref=parent['ref'],unit=pub.unit)
        pub.finish(frames,KEYS,stage='B',ids=IDS,pairs=available)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out','source','pin','comparison','compare_sha'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--approved',choices=['D212_COUNTER_B'],required=True)
    args = vars(parser.parse_args())
    args.pop('approved')
    run(**args)
