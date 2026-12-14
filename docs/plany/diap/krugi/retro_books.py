"""Descriptive attribution of frozen development books. Never generates an order."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[3]/'data/run'
BEGIN, END = pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30')
YEARS = ((END-BEGIN).days+1)/365.25
IDS = [f'S{s}-{i}' for s in [5,6] for i in [1,2,3]]
ROUND = [i for i in range(100,122) if i not in (108,111)]
TOL = 2e-12


def check(value,why):
    if not value:
        raise ValueError(why)


def match(a,b,why):
    if not np.allclose(a,b,rtol=0,atol=TOL):
        raise ValueError((why,np.max(np.abs(np.asarray(a)-b))))


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def input_frame(root,rec,columns=None):
    path = (root/rec['path']).resolve()
    check(path.is_relative_to(root.resolve()) and sha(path)==rec['sha256'],str(path))
    return pd.read_parquet(path,columns=columns)


def indexed(n):
    folder = RUN/f'diap_c{n}_author_01'/'selected'
    saved = {}
    for line in (folder/'lifecycle.jsonl').read_text().splitlines():
        item = json.loads(line)
        if item['status']=='SUCCESS':
            p = folder/item['manifest']
            check(sha(p)==item['manifest_sha256'],str(p))
            m = read(p)
            check(m['name']==item['name'] and m['attempt_id']==item['attempt_id'],'manifest binding')
            name = m['name'].split(':')[-1].replace('CTRL-','control_')
            check(name not in saved,'duplicate')
            saved[name] = m['views']
    return folder,saved


def current(n,label):
    root,all_views = indexed(n)
    v = all_views[label]['primary']
    art = v['artifacts']
    control = all_views['control_'+label[:2]]['normalized_cut_fullraw']['metrics']
    bars = input_frame(root,art['positions'],['ticker','vremya','open','close','div','position'])
    return (input_frame(root,art['dni']),input_frame(root,art['trades']),bars,
            v['metrics'],control,input_frame(root,art['rate']),
            {k:art[k]['sha256'] for k in ('positions','trades','dni','rate')})


def early(n,label,price):
    root = RUN/'diap_unit_replay_author_01'
    folder = root/f'C{n}_{label}'
    record = read(folder/'manifest.json')
    control = read(root/('control_'+label[:2])/'manifest.json')['metrics']
    names = {k+'.parquet':v for k,v in [('dni','days'),('sdelki','trades'),('events','bars')]}
    hashes = {k:record['artifacts'][k] for k in names}
    data = {v:input_frame(folder,dict(path=k,sha256=hashes[k])) for k,v in names.items()}
    keys = ['ticker','vremya']
    saved = data['bars'].rename(columns={'poz':'position'})
    b = price.set_index(keys).reindex(pd.MultiIndex.from_frame(saved[keys])).reset_index()
    check(b.open.notna().all() and len(b)==len(saved)==len(price),'early calendar')
    b['position'] = saved.position.to_numpy()
    return data['days'],data['trades'],b,record['metrics'],control,None,hashes


def journals(label):
    summary = read(HERE/'c103_result.json')
    items = [read(p) for p in (HERE/'c103_artifacts').glob('????????????????????????????????.json')]
    record, = [m for m in items if m['name']==label]
    art = record['artifacts']
    root = RUN/'diap_c103'
    files = sorted((RUN/'diap_c103_book_journals_01').glob(label+'_*_bar_book.parquet'))
    check(len(files)==17,'journal inventory')
    bars = pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    hashes = {p.name:sha(p) for p in files}
    hashes.update({k:art[k]['sha256'] for k in ('dni','sdelki')})
    return (input_frame(root,art['dni']),input_frame(root,art['sdelki']),bars,
            summary['centres'][label],summary['controls'][label[:2]],None,hashes)


def regime(price):
    last = price.groupby(['ticker',price.vremya.dt.normalize()]).close.last().unstack(0)
    slope = last.shift(1)/last.shift(21)-1
    mid = slope.median(axis=1)
    return pd.Series(np.select([slope.count(axis=1)<9,mid>0,mid<0],
                               ['unknown','up','down'],'flat'),index=last.index)


def bucket(hours):
    return np.searchsorted([11,14,18],hours,side='right')


def grouped(values,groups):
    return {str(k):float(x) for k,x in pd.Series(np.asarray(values)).groupby(np.asarray(groups)).sum().items()}


def trades_slice(trades,m):
    t = trades.copy()
    t['vhod'] = pd.to_datetime(t.vhod)
    t['vyhod'] = pd.to_datetime(t.vyhod)
    t = t[t.vhod.dt.normalize().between(BEGIN,END)]
    t = t.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],kind='stable')
    count = min(len(t),max(1,round(len(t)*.05)))
    check(count==m['removed_best5'],'removed count')
    duration = (t.vyhod.dt.normalize()-t.vhod.dt.normalize()).dt.days.clip(upper=2)
    span = duration.fillna(-1).astype(int).astype(str).replace('-1','open')
    hour = bucket(t.vhod.dt.hour)
    top = t.head(count)
    summary = dict(n=len(t),removed=count,top5=float(top.rezultat.sum()),
        gross_wins=float(t.loc[t.rezultat>0,'rezultat'].sum()),gross_losses=float(t.loc[t.rezultat<0,'rezultat'].sum()),
        rest=float(t.iloc[count:].rezultat.sum()),top_tickers=grouped(top.rezultat,top.ticker),
        clock_n=grouped(np.ones(len(t)),hour),duration_n=grouped(np.ones(len(t)),span))
    return summary,dict(clock=grouped(t.rezultat,hour),duration=grouped(t.rezultat,span))


def decompose(t,b):
    when = pd.DatetimeIndex(b.vremya)
    day = when.normalize()
    check(when.is_monotonic_increasing and when.is_unique and when.max()<END+pd.Timedelta(days=1),t)
    x = b.position.to_numpy(float)
    old = np.r_[0.,x[:-1]]
    o,c = b.open.to_numpy(float),b.close.to_numpy(float)
    gap = old*np.log(o/np.r_[o[0],c[:-1]])
    body = x*np.log(c/o)
    dv = old*.87*b['div'].to_numpy() if 'div' in b else b.dividend.to_numpy()
    fee = .0005*np.abs(x-old)
    night = np.r_[True,day[1:]!=day[:-1]]
    keep = day>=BEGIN
    return pd.DataFrame(dict(den=day[keep],ticker=t,x=x[keep],old=old[keep],hour=bucket(when.hour[keep]),
        gap=gap[keep],gapnight=(gap*night)[keep],body=body[keep],div=dv[keep],fee=fee[keep],
        net=(gap+body+dv-fee)[keep]))


def bar_sums(bars,days):
    pieces = []
    for t,b in bars.groupby('ticker',sort=False):
        frame = decompose(t,b)
        by_date = frame.groupby('den').net.sum()
        orig = days.loc[days.ticker==t].set_index('den').net
        match(by_date.reindex(orig.index).fillna(0.).to_numpy(),orig.to_numpy(),t+' daily')
        match(by_date.sum(),orig.sum(),t+' total')
        pieces.append(frame.loc[(frame.x!=0)|(frame.old!=0)])
    active = pd.concat(pieces,ignore_index=True)
    data = {k:float(active[k].sum()) for k in ['gap','body','gapnight','div','fee']}
    data['hours'] = {k:grouped(active[k],active.hour) for k in ['gap','body','fee','div','net']}
    size = np.maximum(active.old,active.x)
    data['size'] = grouped(active.net,np.where(size<1,'partial','full'))
    data['exposed'] = grouped(np.ones(len(active)),np.where(size<1,'partial','full'))
    return data


def drawdowns(net):
    # The contract averages individual drawdowns. Each has its own dates.
    result = {}
    for t in net:
        a = net[t].to_numpy().cumsum()
        loss = a-np.maximum.accumulate(a)
        end = int(loss.argmin())
        peak = int(a[:end+1].argmax())
        path = net.iloc[peak+1:end+1]
        dates = path.index[(path<0).sum(axis=1)>=3]
        result[t] = dict(start=str(net.index[peak].date()),end=str(net.index[end].date()),
            dd=float(loss[end]),sync=float(path.loc[dates,t].sum()),other=float(path.drop(index=dates)[t].sum()))
    return result


def summarize(days,m,rates,market):
    d = days.loc[days.den.between(BEGIN,END)]
    net = d.pivot(index='den',columns='ticker',values='net').sort_index().fillna(0.)
    check(net.shape[1]==17 and not net.empty,'fixed calendar')
    sync = (net<0).sum(axis=1)>=3
    total = net.sum(axis=1)
    trough = total.idxmin()
    tags = market.reindex(net.index).fillna('unknown')
    dd = drawdowns(net)
    match(np.mean([v['dd'] for v in dd.values()])*100,m['prosadka_pct'],'DD')
    match(total.sum()/17/YEARS*100,m['dohodnost_pct'],'income')
    days_active = net.loc[(net!=0).any(axis=1)]
    check(net.index.is_unique and not net.index.hasnans,'calendar')
    result = dict(net=float(total.sum()),fees=float(d.komissiya.sum()),turnover=float(d.oborot.sum()),
        entries=int(d.vhody.sum()),worst=float(total.min()),worst_date=str(trough.date()),
        worst_path=net.loc[trough].to_dict(),sync_loss=float(total[sync].sum()),sync_days=int(sync.sum()),
        market_days=grouped(np.ones(len(total)),tags),market_entries=grouped(d.vhody,d.den.map(market).fillna('unknown')),
        drawdowns=dd,positive=float(total[total>0].sum()),negative=float(total[total<0].sum()),
        losing_sync=float(total[sync&(total<0)].sum()),active_days=len(days_active),
        loss_by_ticker=net.clip(upper=0).sum().to_dict(),profit_by_ticker=net.clip(lower=0).sum().to_dict())
    if rates is not None:
        rate = rates.set_index('date').rate.reindex(net.index)
        check(rate.notna().all(),'missing rate')
        cal = net.index.to_series().diff().dt.days.fillna(1)
        cost = rate*cal/365*d.groupby('den').eksp.sum().reindex(net.index)
        result['carry_cost'] = float(cost.sum())
        result['excess'] = result['net']-result['carry_cost']
    return result,dict(regime=grouped(total,tags),years=grouped(total,total.index.year),
                       tickers=net.sum().to_dict()),d


def gates(m,ctrl,s):
    keys = ['sharpe_ew','prosadka_pct','dohodnost_pct','dolya_pribylnyh_dnej_pct','mera',
        'without_best5','years','R1','R2','ekspoziciya_pct']
    margin = dict(sharpe=m['sharpe_ew']-1.5,drawdown=m['prosadka_pct']-ctrl['prosadka_pct'],
        measure=ctrl['mera']-m['mera'],years=min(m['years'].values()),
        without_best5=m['without_best5']-(.7 if s=='S5' else 1.))
    flags = {k:(v>0 if k=='years' else v>=0) for k,v in margin.items()}
    if 'primary_screen' in m and 'conditions' not in m['primary_screen']:
        check(flags==m['primary_screen'],'primary flags')
    return dict(metrics={k:m[k] for k in keys},margin=margin,passed=flags,
                control={k:ctrl[k] for k in keys if k in ctrl})


def analyze(n,label,price,market):
    data = early(n,label,price) if n<103 else journals(label) if n==103 else current(n,label)
    days,trades,bars,m,ctrl,rates,hashes = data
    daily,slices,d = summarize(days,m,rates,market)
    tr,other = trades_slice(trades,m)
    paths = bar_sums(bars,d)
    match(paths['fee'],daily['fees'],'fee')
    match(paths['gap']+paths['body']+paths['div']-paths['fee'],daily['net'],'money')
    match(tr['rest']+tr['top5'],daily['net'],'trades')
    return dict(daily=daily,trades=tr,bars=paths,slices={**slices,**other},
                hashes=hashes,**gates(m,ctrl,label[:2]))


def run(out):
    out.mkdir(exist_ok=False)
    root,saved = indexed(104)
    record = saved['S5-1']['primary']['artifacts']['positions']
    with (out/'journal.jsonl').open('x') as log:
        def emit(**kw):
            print(json.dumps(kw,sort_keys=True),file=log,flush=True)
        emit(status='START',script=sha(Path(__file__)),regime=record['sha256'],
             contract=sha(HERE.parent/'kartochki/RETRO_R_121.md'))
        price = input_frame(root,record,['ticker','vremya','open','close','div'])
        market = regime(price)
        source = saved['control_S5']['normalized_cut_standard']['artifacts']['positions']
        emit(status='STANDARD',sha=source['sha256'])
        price = input_frame(root,source,['ticker','vremya','open','close','div'])
        for n in ROUND:
            for label in IDS:
                key = f'C{n}:'+label
                path = out/(key.replace(':','_')+'.json')
                emit(status='READ',key=key)
                try:
                    value = analyze(n,label,price,market)
                    with path.open('x') as f:
                        f.write(json.dumps(value,sort_keys=True,allow_nan=False))
                    emit(status='OK',key=key,sha=sha(path))
                except Exception as exc:
                    emit(status='ERROR',key=key,reason=str(exc)[:240])
        emit(status='END')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
