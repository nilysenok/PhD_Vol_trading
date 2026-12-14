"""C126 attribution of observed rights and filled pairs. No strategy calls."""
from collections import Counter
import json
import pandas as pd
from retro_books import check, match, BEGIN, END


def synchronous(days,daily):
    rows = days[days.den.between(BEGIN,END)]
    net = rows.pivot(index='den',columns='ticker',values='net').sort_index().fillna(0.)
    sync = net[(net<0).sum(axis=1)>=3]
    gain,loss = 0.,0.
    for t,dd in daily['drawdowns'].items():
        s = sync[t]
        window = s[(s.index>dd['start'])&(s.index<=dd['end'])]
        match(window.sum(),dd['sync'],'sync')
        gain += float(window.clip(lower=0).sum())
        loss += float(window.clip(upper=0).sum())
    return [gain,loss]


def state(row):
    if row.reason=='base':
        return '+'
    if row.reason=='sell':
        return '-'
    info = json.loads(row.stats)
    check(info['A']=='0','nonzero A')
    return 'balanced' if info['n'] else 'empty'


def index_rights(t,reference,detail,deals):
    events = {(r.ticker,r.signal_date):r.source_id for r in t['events'].itertuples() if r.signal_date>=BEGIN}
    fills = {(r.ticker,r.date):r.vyhod for r in deals.itertuples()}
    check(len(fills)==len(deals) and set(fills)<=events.keys(),'trade keys')
    if reference:
        return {key:('base',key[1],()) for key in events}
    chosen = {r.source_id for r in t['decisions'].itertuples() if r.selected}
    signal,rights,exits = {},Counter(),[]
    for ticker,frame in t['evening'].groupby('ticker'):
        data = list(frame.sort_values('day').itertuples())
        for i,r in enumerate(data):
            if r.day<BEGIN or not r.admitted:
                continue
            key = ticker,r.day
            if r.reason=='base':
                signal[key] = ('base',r.day,())
                continue
            check(r.reason=='extra' and i>=3,'extra')
            info = json.loads(r.stats)
            source,group = pd.Timestamp(info['s']),tuple(info.get('group',()))
            signal[key] = ('extra',source,group)
            seq = data[i-3:i+1]
            s = next(x for x in seq[:2] if x.day==source)
            codes = [state(x)+code((ticker,x.day),events,chosen,fills,x.reason) for x in seq]
            rights['/'.join([str(r.day.year),str((r.day-source).days),state(r),state(s),
                             ','.join(group) or '.',*codes])] += 1
            u = seq[2].day
            sale = fills.get((ticker,u))
            if pd.notna(sale) and u<sale.normalize()<r.day:
                exits.append([ticker,str(u.date()),sale.isoformat(),str(r.day.date())])
    check(signal.keys()==events.keys(),'event coverage')
    detail.update(rights=dict(rights),raw_exits=sorted(exits))
    return signal


def code(key,events,chosen,fills,reason):
    if key not in events:
        return 'NN'
    status = 'F' if key in fills else 'S' if events[key] in chosen else 'R'
    return ('B' if reason=='base' else 'E')+status


def addition_cost(t,deals,keys):
    days = t['dni'].loc[t['dni'].den.between(BEGIN,END)].copy()
    rate = t['rate'].set_index('date').rate.reindex(sorted(days.den.unique()))
    costs = rate*rate.index.to_series().diff().dt.days.fillna(1.)/365
    days['cost'] = days.den.map(costs)*days.eksp
    check(days.cost.notna().all(),'rate availability')
    groups = {k:v.set_index('den').sort_index() for k,v in days.groupby('ticker')}
    money = [0,0.,0.,0.,0.,0.]
    for r in deals.itertuples():
        if (r.ticker,r.date) in keys:
            last = END if pd.isna(r.vyhod) else r.vyhod.normalize()
            z = groups[r.ticker].loc[r.date:last]
            match(z.net.sum(),r.rezultat,'deal')
            for i,v in enumerate([1,r.rezultat,float(z.komissiya.sum()),float(z.cost.sum()),
                                  r.rezultat-r.rest,r.rest]):
                money[i] += v
    check(money[0]==len(keys),'coverage')
    return money


def split(x,y,signals,records):
    a,b = records[x],records[y]
    left,right = signals[x],signals[y]
    totals = {}
    for pair in sorted(a.keys()|b.keys()):
        if pair in a and pair in b:
            kind,s,h = left[pair]
            other,u,j = right[pair]
            check(kind==other,'base signal changed')
            label = '/'.join(['common',kind,'same' if s==u else 'different',
                              'same' if h==j else 'different'])
        elif pair in a:
            label = 'a/'+left[pair][0]+('/yes' if pair in right else '/no')
        else:
            label = 'b/'+right[pair][0]+('/yes' if pair in left else '/no')
        row = totals.setdefault(label,[0,0.,0.,0.,0.])
        row[0] += 1
        for i,record in enumerate([a,b],1):
            if pair in record:
                row[i] += record[pair].net
                row[i+2] += record[pair].rest
    for i,record in enumerate([a,b],1):
        for j,key in ((i,'net'),(i+2,'rest')):
            match(sum(getattr(v,key) for v in record.values()),sum(v[j] for v in totals.values()),key)
    return totals
