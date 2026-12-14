"""Independent generated-only scientific A API. Historical entry intentionally absent."""
import pandas as pd
import math
from revision_market_check_core import split_books,daily,need,close,START,END
from revision_market_check_paths import campaigns
from revision_market_check_signals import signals
from revision_market_check_labels import labels,drawdowns
from revision_market_check_pairs import overlaps,correlations
KEYS=dict(D=['i','t','d'],T=['i','t','entry'],F=['i','t','signal'],H=['i','t','d','h'],J=['i','t'],L=['i','j','d'],P=['i','j','part','field'],R=['t','d'])
INTS=set('i j present buy sell w5 bars nights width selected overlap n loss h'.split())


def publishable(name,frame):
    frame=frame.sort_values(KEYS[name],kind='stable').reset_index(drop=True)
    need(not frame.duplicated(KEYS[name]).any(),'Duplicate output key')
    for c in frame:
        if c in INTS:frame[c]=frame[c].astype('int64')
        elif c in ('regime','vol','liq'):frame[c]=pd.array(frame[c],dtype='Int64')
        elif c not in set('t d signal route reason status opportunity entry exit lo_at hi_at peak bottom recovery part field'.split()):frame[c]=frame[c].astype('float64')
    return frame


def derive(books,on_book=None):
    frames,calendar,tickers=split_books(books);ds=[];hs=[];ts=[];fs=[];rates=None
    for i,tables in sorted(books.items()):
        try:
            current=tables['rate'].sort_values('date').reset_index(drop=True)
            if rates is None:rates=current
            else:pd.testing.assert_frame_equal(rates,current,check_exact=True,check_dtype=False)
            d,h,bb=daily(i,tables,frames[i],calendar);t=campaigns(i,tables,frames[i],bb,d);f=signals(i,tables,frames[i])
            filled={(r.t,r.entry) for r in f.itertuples() if r.entry is not None};need(filled=={(r.t,r.entry) for r in t.itertuples()},'Trade/signal entry inventory')
            ds.append(publishable('D',d));hs.append(publishable('H',h));ts.append(publishable('T',t));fs.append(publishable('F',f))
            if on_book is not None:on_book(i)
        except BaseException as e:e.book_i=i;raise

    d=pd.concat(ds,ignore_index=True);h=pd.concat(hs,ignore_index=True);t=pd.concat(ts,ignore_index=True);f=pd.concat(fs,ignore_index=True)
    r=labels(frames[0],calendar);j=drawdowns(d);measurement=[x for x in calendar if START<=x<END];l=overlaps(t,measurement);p=correlations(d,l)
    for row in j.itertuples():close(row.dd,row.sync+row.other)
    lookup={(int(r.i),r.t,r.d):float(r.net) for r in d.itertuples()}
    for key,part in h.groupby(['i','t','d']):close(math.fsum(float(x) for x in part.net),lookup[key])
    return {name:publishable(name,frame) for name,frame in dict(D=d,T=t,F=f,H=h,J=j,L=l,P=p,R=r).items()}
