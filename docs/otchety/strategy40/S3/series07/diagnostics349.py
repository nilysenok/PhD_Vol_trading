"""Descriptive contrasts on signed trials. Never simulate a strategy or read price files."""
import numpy as np
import pandas as pd
from history349 import chain
from tables7 import table,load
from path7 import compare

EPS = 1.e-10
FIELDS = ['months','state','trades','rights','main_orders','main_fills','main_held',
          'main_G','main_P','main_C']


def contrast(b,c):
    m = b['months']
    np.testing.assert_array_equal(m,c['months'])
    assert (m[:144]<540).all() and (m[144:]>=540).all()
    np.testing.assert_array_equal(np.unique(m[144:]),np.arange(540,624))
    changed = np.logical_or.reduce([np.abs(b[k]-c[k])>1.e-12 for k in FIELDS[-3:]])
    rows = []
    for lo,hi,omit in [(540,588,561),(588,624,620)]:
        mask = (m>=lo)&(m<hi)
        def pair(x):
            v = (x['main_G'][mask]-x['main_C'][mask]).sum(1)*100/17
            return v,x['main_P'][mask].sum()/17
        x,p = pair(b)
        y,q = pair(c)
        assert p>0 and q>0
        diff = x-y
        mm = m[mask]
        months = np.bincount(mm-lo,weights=diff,minlength=hi-lo)
        rows.append(dict(net=diff.sum(),eq=(x.sum()/p-y.sum()/q)*min(p,q),
                cap=p-q,mc=len(np.unique(mm[changed[mask].any(1)])),
                tc=changed[mask].any(0).sum(),plus=(months>EPS).sum(),
                minus=(months< -EPS).sum(),without=diff[mm!=omit].sum()))
    result = {k+str(j):v for j,item in enumerate(rows,1) for k,v in item.items()}
    for key in ('rights','main_fills','main_orders'):
        result[key] = int((b[key]!=c[key]).sum())
    result['ok'] = all(r['mc']>=12 and r['tc']>=3 for r in rows)
    result['win'] = all(min(r['net'],r['eq'])>EPS for r in rows)
    return result


def components(b,h):
    result={}
    dates=b['months'][-1765:]
    np.testing.assert_array_equal(dates,h['months'][-1765:])
    for tag,use in [('1',dates<588),('2',dates>=588)]:
        def change(k):
            return 100*(b[k][use]-h[k][use])
        cash=change('gross')-change('fee')
        for k in ('night','intra','payout','fee','interest'):
            result[k+tag]=change(k).sum()
        pure=change('night')+change('intra')-change('fee')
        np.testing.assert_allclose(pure+change('payout'),cash,atol=1.e-9,rtol=0.)
        direct=((b['main_G'][-1765:]-b['main_C'][-1765:])-
                (h['main_G'][-1765:]-h['main_C'][-1765:]))[use]
        np.testing.assert_allclose(100*direct.mean(1),cash,atol=1.e-9,rtol=0.)
        result['clean'+tag]=pure.sum()
        result['total'+tag]=cash.sum()
        result['changed_days'+tag]=int((np.abs(change('payout'))>EPS).sum())
        result['largest'+tag]=max(np.abs(change('payout')))
    return result


def changes(b,h):
    delta=(b['payout']-h['payout'])*100
    held=b['main_held'].astype(bool)
    old=h['main_held'].astype(bool)
    n=len(held)
    assert n==len(b['months'])*9
    k=h['state']
    np.testing.assert_array_equal(k,b['state'])
    serial=(k&~np.vstack([np.zeros((1,17),bool),k[:-1]])).cumsum(0)
    events=[]
    for i in np.flatnonzero(abs(delta)>EPS):
        day=i+len(b['months'])-len(delta)
        rows=slice(9*day-1,9*day+8)
        x,y=held[rows],old[rows]
        # An absent entitlement can only reduce an observed nonnegative payout.
        support=(x&~y) if delta[i]>0 else (y&~x)
        assert support.any()
        names=np.nonzero(support.any(0))[0]
        book=b if delta[i]>0 else h
        affected={str(j+1):[] for j in names}
        for step,j in zip(*np.where(support)):
            s=9*day+step
            buy=np.flatnonzero(book['main_fills'][:s,j]>0)[-1]
            r=[q for q in (buy-2,buy-1) if q>=0 and book['main_orders'][q,j]>0
               and q+1+(q%9!=8)==buy]
            assert len(r)==1 and k[r[0],j]
            affected[str(j+1)].append(int(serial[r[0],j]))
        events.append(dict(session=int(i)+1,month=int(b['months'][day]),delta=delta[i],
                    names=len(names),support=' '.join(j+'='+'/'.join(map(str,sorted(set(xs))))
                        for j,xs in affected.items())))
    assert abs(sum(v['delta'] for v in events)-delta.sum())<1.e-7
    return events


def gather(df):
    from checks10.spans import describe,compare as episodes
    comparisons,paths,stats,payments = [],[],[],[]
    for n in range(310,350):
        group = load(n,fields=FIELDS+['main_rights','payout','night','intra','interest','gross','fee'])
        reference = {key:describe(b,k0=key=='K0') for key,b in group.items() if key in ['K0','K1','H',*'ABCDEFGIJ']}
        for k,r,s in zip('ABC','DEF','GIJ'):
            idx = str(n)+k
            a = group[k]
            saved = df.loc[idx]
            payments.extend(dict(name=idx,**row) for row in changes(a,group['H']))
            for label,t in zip(('K0','K1','H','first','second'),('K0','K1','H',r,s)):
                vals = contrast(a,group[t])
                first,second = reference[k][0],reference[t][0]
                same=episodes(a,group[t],first,second)
                for field in ('common','added','removed','same_buy','top3_common','held_overlap','distance'):
                    vals[field]=same[field]
                for field in ('h1','h2'):
                    vals[field+'_capital']=same[field]['capital']
                    vals[field+'_ref_capital']=same[field]['ref_capital']
                comparisons.append(dict(name=idx,role=label,ref=t,**vals))
                if label in ('K0','K1'):
                    tag = 'k1_' if label=='K1' else ''
                    for j,half in enumerate(('early','late'),1):
                        assert abs(vals['net'+str(j)]-saved[tag+half])<1.e-8
                        assert abs(vals['eq'+str(j)]-saved['equal_'+tag+half])<1.e-8
            values = compare(a,group['H'])
            for name in (k,'K0','K1','H',r,s):
                _,info=reference[name]
                row=dict(name=idx,ref=name,episodes=info['episodes'],tickets=info['tickets'],
                         median_duration=info['episode_hours'][1],paid_hours=info['held_hours'][1],
                         trade_hours=info['trade_hours'][1],best3=info['best3'])
                for field in ('short','long','short_pp','long_pp'):
                    row[field]=info[field]
                row['middle_pp']=group[name]['trades'][:,3].sum()-info['short_pp']-info['long_pp']
                row.update(components(group[name],group["H"]))
                stats.append(row)
            delta = values[7]-values[9]
            rep = values[11]-values[13]
            paths.append(dict(name=idx,pre=values[1],same=values[3],post=values[5],
                        new=values[7],omitted=values[9],other=delta,rep=rep,
                        nrep=values[10],npre=values[0],npost=values[4],nsame=values[2],
                        nnew=values[6],nomit=values[8],matched=sum(values[:6:2]),
                        total=sum(values[1:6:2])+delta+rep))
    c = pd.DataFrame(comparisons).set_index(['role','name'])
    h = c.loc['H']
    p = pd.DataFrame(paths).set_index('name')
    assert (p.total-h.net1-h.net2).abs().max()<.004
    return c,p,pd.DataFrame(stats).set_index(['name','ref']),pd.DataFrame(payments)


def out(title,data):
    print('\n## '+title+'\n')
    print(table(['Имя',*data.columns],data.round(3).reset_index().values.tolist()))


def reduced(d):
    mask = d.targets.copy()
    result = [int(mask.sum())]
    for group in [('equal_early','equal_late'),('omit_year','omit_stock')]:
        mask &= (d[list(group)]>0).all(axis=1)
        result.append(int(mask.sum()))
    mask &= d.near==0
    return result+[int(mask.sum())],d[mask]


def render(all_data):
    df = all_data[all_data.current]
    d = df[df.series==7]
    c,p,spans,payments = gather(d)
    h = c.loc['H']
    k = c.loc['K0']
    print('# S3 · сравнения по сохранённым книгам 310–349\n')
    print('Выборка [по методу](METHOD349.md). Деньги в п. п., занятость в днях капитала. '
          'Части 1 и 2 соответствуют 2015–18 и 2019–21. Срезы для описания уже принятых решений.')
    print('\nПоследовательности по сериям и вместе до перевыборки.\n')
    for num,v in [*df.groupby('series'),('Все',df)]:
        print('*',num,'→',*chain(v)[0])
    picks = chain(d)[1].sort_values('negative')
    print('\nУсловные обозначения столбцов в попарном разборе. net и eq — прямое сравнение и '
          'на меньшей загрузке, cap — разность загрузок, mc и tc — изменённые месяцы и имена, '
          'plus и minus — положительные и отрицательные месяцы, without — без октября 2016 '
          'в первой части и сентября 2021 во второй. Порог знака 10⁻¹⁰ п. п.')
    out('Срез до перевыборки',picks[['early','late','equal_early','equal_late',
        'k1_early','k1_late','stress0','stress1','negative','q5']])
    for tag in ('K0','H','first','second'):
        out('Сравнение с '+tag,c.loc[tag].loc[picks.index,['ref','net1','net2','eq1','eq2',
            'cap1','cap2','mc1','mc2','tc1','tc2','plus1','minus1','plus2','minus2','without1','without2']])
    print('\nВклад первых покупок в том же включении k в сравнении с H. pre, same, post '
          'обозначают более раннюю, одновременную и позднюю. new и omitted — деньги новых и '
          'упущенных покупок с исходным знаком, other даёт их разность. rep — разность денег '
          'повторных покупок. n в начале означает количество, matched — все общие. '
          'Вклад включает изменения выхода. Суммы из округлённых до 0,001 групп.')
    out('Эпизоды',p.loc[picks.index])
    blocks = pd.concat([d[['block','fee','idle','joint','delta']],p,h[['cap1','cap2']]],axis=1)
    out('Медианы в блоках',blocks.groupby('block').median())
    print('\nПервый и второй условные контроли — D/G для A, E/I для B и F/J для C. '
          'Поля rights, main_orders и main_fills считают различия ячеек. ok требует охвата '
          'в обеих частях, win требует двух плюсов до и после выравнивания.')
    print('\nПолные [попарные сравнения](PAIRS349.csv) и [эпизоды](EPISODES349.csv).')
    return c,p,spans,payments
