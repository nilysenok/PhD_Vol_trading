"""Audit replacements against the reference sale, cash alternative and complete-cycle minimum."""
import sys
import json
from unittest.mock import patch
import numpy as np
import s3audit as audit
from s3audit import a,BASE,HALVES,table

ordinary = audit.assess


def check(z,dates):
    cycles = z['cycles']
    src,orders,fills = (z['main_'+key] for key in ('source','orders','fills'))
    a.require(len(cycles)==(src>=0).sum()==int(z['main_pairs']),'assignments')
    months = np.repeat(dates.astype('datetime64[M]'),9)
    offset = len(fills)-len(months)
    active = [[],[]]
    names = [set(),set()]
    purchases = edge = sales = 0
    for t,i,j,s,b,e,net,open_ in cycles:
        t,i,j,s,b,e = map(int,(t,i,j,s,b,e))
        a.require(src[t,j]==i,'link')
        first = months[t-offset]
        future = np.flatnonzero(months[t-offset:]!=first)
        end = t+future[0] if len(future) else len(fills)
        sold = np.flatnonzero(fills[t:end,i]<0)
        bought = np.flatnonzero(fills[t:end,j]>0)
        a.require(s==(t+sold[0] if len(sold) else -1),'sale')
        a.require(b==(t+bought[0] if len(bought) else -1),'entry')
        a.require(not (orders[t:s if s>=0 else end,j]>0).any(),'order before sale')
        sales += int(s>=0)
        if b<0:
            continue
        purchases += 1
        a.require(b>s>=t,'seat')
        if open_:
            edge += 1
            a.require(e==len(fills) and not (fills[b+1:,j]<0).any(),'edge')
            continue
        a.require(fills[e,j]==-1 and e>b and not (fills[b+1:e,j]<0).any(),'cycle')
        part = int(first>=np.datetime64('2019-01'))
        active[part].append(first)
        names[part].add(j)
    counts = [(len(set(days)),len(stocks),len(days)) for days,stocks in zip(active,names)]
    d = 100*(z['gross']-z['fee']-z['cash_net'][-len(dates):])
    np.testing.assert_allclose(d.sum(),cycles[:,6].sum(),rtol=0,atol=1e-8)
    cash = [d[a.rubrics(dates)[label]].sum() for label in HALVES]
    ok = all(m>=12 and tickers>=3 for m,tickers,n in counts)
    return ok,[len(cycles),sales,purchases,edge,' и '.join('/'.join(map(str,row)) for row in counts),
               ' / '.join(f'{v:+.3f}' for v in cash)]


def assess(n,attempt):
    verdict,files = ordinary(n,attempt)
    folder = BASE/str(n)/attempt
    original = BASE/'85/01/H.npz'
    a.require(a.digest(original)=='32dfa43e154bf12308798271710bbcb8a1f0487bf8a945eeeeddcfade3c226d3','H85')
    with np.load(original) as h,np.load(folder/'H.npz') as replay:
        for i in ('held','fills','orders','P','G','C','E','M'):
            np.testing.assert_array_equal(h['main_'+i],replay['main_'+i])
    dates = a.read_dates()
    rows = []
    data = json.loads(files[f'out{n}.json'])
    for k in 'ABC':
        with np.load(folder/(k+'.npz')) as z:
            enough,obs = check(z,dates)
            missing = data['candidates'][k]['insufficient']
            rows.append([k,'REJECT' if enough and not missing else 'INSUFFICIENT',*obs])
    status = 'REJECT' if any(r[1]=='REJECT' for r in rows) else 'INSUFFICIENT'
    for name in (f'VERIFY{n}.md',f'REPORT{n}.md'):
        files[name] = files[name].replace('· '+verdict,'· '+status,1).replace('s3audit.py','s3power.py')
        files[name] = files[name].replace('Идея | Исход |','Идея | По общей книге |')
        files[name] += '\n'+table(['Идея','Итог','Пар','Продаж','Покупок','Край','Месяцы / бумаги / циклы',
                                   'К кешу по частям'],rows)+'\n'
        files[name] += ('\nСверены контроль H с 85, продажа прежней бумаги раньше покупки, совпадение '
                        'каждого назначения с исполнениями и число закрытых циклов. '
                        'Порог полных циклов в каждой части равен 12 месяцам назначения и трём именам. '
                        'Итог учитывает как покрытие общей книги, так и мощность самой замены.\n')
    return status,files


if __name__=='__main__':
    with patch.object(audit,'assess',assess):
        audit.main(int(sys.argv[1]),sys.argv[2])
