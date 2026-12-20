"""Recompute diagnostic comparisons only from the signed forecast archive."""
from hashlib import sha256
import numpy as np
import admit7

NAMES = ['X','RAW','RES','Q','QRES']
PAIRS = [(2,0),(1,0),(2,1),(3,0),(4,3),(4,0)]


def diagnostic(z,scores):
    pred = z['forecast']
    if not len(pred):
        assert scores['total'] is None
        return [],False
    assert pred.shape==(len(z['days']),5)
    orders = pred>.1
    filled = orders & z['paid'][:,None]
    net = filled * z['net'][:,None]
    gross = filled * z['gross'][:,None]
    year = np.array([s[:4] for s in z['days']])
    symbol = z['tickers']
    errors = (pred-z['gross'][:,None])**2
    annual = year<'2019'
    assert np.isfinite(errors).all()
    def metrics(keep,i,j,registered):
        diff = (net[:,i]-net[:,j])[keep]
        st = dict(n=keep.sum(),days=len(set(z['days'][keep])),
                  base_mse=errors[keep,j].mean(),new_mse=errors[keep,i].mean(),
                  orders_changed=(orders[keep,i]!=orders[keep,j]).sum(),
                  fills_changed=(filled[keep,i]!=filled[keep,j]).sum(),
                  net_delta=diff.sum(),base_net=net[keep,j].sum(),new_net=net[keep,i].sum(),
                  gross_delta=(gross[keep,i]-gross[keep,j]).sum(),
                  joint_losses=((net[keep,i]<0)&(net[keep,j]<0)).sum(),
                  both=(filled[keep,i]&filled[keep,j]).sum())
        for k,v in st.items():
            assert np.isclose(v,registered[k],rtol=1e-10,atol=1e-10),(k,v,registered[k])
        return st
    rows = []
    passed = []
    for idx,(i,j) in enumerate(PAIRS):
        metrics(np.ones(len(pred),bool),i,j,scores['total'][idx])
        for name,value in [('year',year),('symbol',symbol)]:
            for v in set(value):
                metrics(value==v,i,j,scores[name][v][idx])
        verdict = []
        for label,mask in [('first',annual),('second',~annual)]:
            if not mask.any():
                verdict.append(False)
                continue
            x = scores['parts'][label][idx]
            m = metrics(mask,i,j,x)
            changed = net[mask,i]-net[mask,j]
            omitted = [min(sum(changed[field[mask]!=k]) for k in set(field[mask]))
                       for field in (year,symbol)]
            d = m['base_mse']-m['new_mse']
            verdict.append(d>0 and min(*omitted,m['net_delta'])>0)
            rows.append([NAMES[i]+'/'+NAMES[j],label,m['n'],m['days'],round(d,7),
                         m['orders_changed'],m['fills_changed'],m['both'],m['joint_losses'],
                         round(m['gross_delta'],4),round(m['net_delta'],4),
                         *[round(v,4) for v in omitted]])
        if idx==4:
            passed = verdict
    return rows,all(passed)


def verify(first,data,folder,table):
    n,attempt = first['number'],first['attempt']
    ext = first['external']
    assert ext==admit7.manifest(n,attempt)
    add = admit7.count(n)
    out = []
    for k,row in data['candidates'].items():
        extra = row['extended_dsr']
        assert extra['N']==row['repeated_dsr']['N']+add
        out.append([k,extra['N'],round(extra['dsr'],7) if extra['dsr'] is not None else 'н/д'])
    text = [table(['Идея','N со всеми просмотрами','Расширенный DSR'],out)]
    ev = data['evidence']
    assert ext['family']==ev['family']
    text.append('События внешнего ряда по доступным утрам. '+str(ev['coverage'])+'.')
    for label,part in ev.get('screens',{}).items():
        path = folder/(label+'.npz')
        assert sha256(path.read_bytes()).hexdigest()==part['sha']
        with np.load(path,allow_pickle=False) as z:
            values,positive = diagnostic(z,part['results'])
        status = 'недостаточно для исполнимости' if part['unresolved'] else (
                 'есть совместный плюс' if positive else 'нет совместного плюса')
        text.extend([f'Подача {label}. У QRES/Q {status}. Охват {part["stats"]}.',
              table(['Пара','Часть','Случаи','Дни','Снижение MSE','Δ приказов по числу различий',
                     'Различия исполнений','Обе покупки','Общие убытки','Δ вал.','Δ чист.',
                     'Худший без года','Худший без имени'],values)])
    return '\n\n'.join(text)
