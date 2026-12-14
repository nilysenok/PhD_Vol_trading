"""Author A. Read only saved R positions and orders from pre-registered books."""
import argparse
from contextlib import nullcontext
from itertools import combinations
import math
from statistics import median
import numpy as np
import pandas as pd
from revision_market_author_io import IDS,BASE,BASKET,ROUNDS,ROOT,Publish,archives,code,need
from revision_market_author_book import BEGIN,END,RANGE,bind,panel,funnel,trades,frame,equal

KEYS = dict(D='i t d',T='i t entry',F='i t signal',H='i t d h',J='i t',L='i j d',
            P='i j part field',R='t d')


def sign(x):
    return int(x>0)-int(x<0)


def context(tapes):
    close,amount = {},{}
    for t,b in tapes.items():
        key = b.vremya.dt.normalize()
        close[t] = b.close.groupby(key).last()
        if {'volume','high','low'}<=set(b):
            value = (((b.high+b.low)+b.close)/3.)*b.volume
            amount[t] = value.groupby(key).agg(math.fsum)
    c = pd.DataFrame(close).sort_index()
    v = pd.DataFrame(amount).reindex_like(c)
    slope = c.shift(1)/c.shift(21)-1
    regime = slope.median(axis=1).where(slope.count(axis=1)>=9)
    rows = []
    for t in BASKET:
        prices = c[t].tolist()
        values = v[t].tolist()
        vh,lh = [],[]
        for j,d in enumerate(c.index):
            vol = liq = None
            if j>=21 and all(math.isfinite(x) for x in prices[j-21:j]):
                rms = math.sqrt(math.fsum((r:=math.log(prices[q]/prices[q-1]))*r for q in range(j-20,j))/20.)
                if len(vh)>=20:
                    vol = sign(rms-median(vh))
                vh.append(rms)
            if j>=20 and all(math.isfinite(x) for x in values[j-20:j]):
                m = median(values[j-20:j])
                if len(lh)>=20:
                    liq = sign(m-median(lh))
                lh.append(m)
            if d>=BEGIN:
                reg = regime.iat[j]
                rows.append((t,str(d.date()),None if pd.isna(reg) else sign(reg),vol,liq))
    return frame(rows,'t d regime vol liq').astype({k:'Int64' for k in ('regime','vol','liq')})


def drawdown(i,D):
    net = D.pivot(index='d',columns='t',values='net').sort_index()
    sync = (net<0).sum(axis=1).to_numpy()>=3
    rows = []
    for t in net:
        a = np.cumsum(net[t].to_numpy())
        loss = a-np.maximum.accumulate(a)
        end = int(loss.argmin())
        peak = int(a[:end+1].argmax())
        if loss[end]==0:
            rows.append((i,t,None,None,None,0.,0.,0.))
            continue
        later = np.flatnonzero(a[end+1:]>=a[peak])
        recovery = net.index[end+1+later[0]] if len(later) else None
        index = slice(peak+1,end+1)
        flow = net[t].to_numpy()[index]
        parts = [math.fsum(flow[sync[index]==flag]) for flag in (True,False)]
        equal(sum(parts),loss[end],'drawdown path')
        rows.append((i,t,net.index[peak],net.index[end],recovery,loss[end],*parts))
    return frame(rows,'i t peak bottom recovery dd sync other')


def merge_intervals(T):
    spans = []
    for r in T.sort_values('entry').itertuples():
        a = pd.Timestamp(r.entry)
        b = pd.Timestamp(r.exit) if not pd.isna(r.exit) else END+pd.Timedelta(days=1)
        need(a<b,'nonpositive interval')
        if not spans or spans[-1][1]<a:
            spans.append([a,b])
        else:
            spans[-1][1] = max(spans[-1][1],b)
    return spans


def overlap(a,b):
    left = right = 0
    days = set()
    while left<len(a) and right<len(b):
        x,y = a[left]
        z,w = b[right]
        first,last = max(x,z),min(y,w)
        if first<last:
            d = first.normalize()
            while d<last:
                days.add(str(d.date()))
                d += pd.Timedelta(days=1)
        if y<=w:
            left += 1
        if w<=y:
            right += 1
    return days


def pair_stat(a,b):
    n = len(a)
    loss = int(((a<0)&(b<0)).sum())
    if n<2:
        return n,None,None,loss
    x,y = a-(math.fsum(a)/n),b-(math.fsum(b)/n)
    num = math.fsum(x*y)
    scale = math.sqrt(math.fsum(x*x)*math.fsum(y*y))
    corr = None if not scale or np.ptp(a)==0 or np.ptp(b)==0 else num/scale
    return n,num/(n-1),corr,loss


def pair_panels(D,T):
    fields = ['gn','gi','b','dv','fee','net','xs']
    active,by,held = {},{},{}
    for i,book in D.groupby('i'):
        days = book.sort_values(['d','t']).groupby('d')
        active[i] = days.exp.max().to_numpy()>0
        by[i] = days[fields].agg(math.fsum)/17.
        held[i] = merge_intervals(T[T.i==i])
    dates = by[0].index
    parts = {'R':np.ones(len(dates),bool),'R1':dates<'2019','R2':dates>='2019'}
    L,P = [],[]
    for i,j in combinations(RANGE,2):
        dates_both = overlap(held[i],held[j]).intersection(dates)
        L.extend((i,j,d,1) for d in sorted(dates_both))
        extra = {'common':active[i]&active[j],'overlap':dates.isin(dates_both)}
        for part,mask in parts.items():
            for field in fields+list(extra):
                col = 'net' if field in extra else field
                chosen = mask&extra[field] if field in extra else mask
                P.append((i,j,part,field,*pair_stat(by[i][col].to_numpy()[chosen],
                                                   by[j][col].to_numpy()[chosen])))
    return frame(L,'i j d overlap'),frame(P,'i j part field n cov corr loss')


def reduce_books(get,unit):
    batches = []
    for i in RANGE:
        with unit(IDS[i]):
            books = get(i)
            digest,tapes,rate = bind(books)
            if i==0:
                reference = digest
                R = context(tapes)
            need(digest==reference,'incompatible source grid',i)
            D,H = panel(i,tapes,rate,books['dni'])
            F = funnel(i,books,tapes)
            T = trades(i,books,tapes,D,F)
            J = drawdown(i,D)
            batches.append(dict(D=D,T=T,H=H,F=F,J=J))
            del books,tapes
    tables = {k:pd.concat([b[k] for b in batches],ignore_index=True) for k in batches[0]}
    tables['R'] = R
    tables['L'],tables['P'] = pair_panels(tables['D'],tables['T'])
    return {k:f.sort_values(KEYS[k].split()).reset_index(drop=True) for k,f in tables.items()}


def derive(books):
    need(set(books)==set(RANGE),'12 books required')
    return reduce_books(books.__getitem__,lambda name:nullcontext())


def run(out):
    pub = Publish(out,['meta'+str(n) for n in ROUNDS]+IDS)
    with pub.unit('run'):
        code(pub,'A')
        roots = archives(pub)
        reasons = {f'{n}:{s}':r.ref_reasons(roots[124],s) for n,r in roots.items() for s in ('S5','S6')}
        ref = {k:not why for k,why in reasons.items()}
        tables = reduce_books(lambda i:roots[int(IDS[i][1:4])].tables(i),pub.unit)
        pub.finish(tables,KEYS,ref=ref,ref_reasons={k:v for k,v in reasons.items() if v},stage='A',ids=IDS)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--approved',choices=['D212_MARKET_A'],required=True)
    run(parser.parse_args().out)
