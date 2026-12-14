"""Only R: audit frozen books, never create or change strategy positions."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import retro_books as rb
from retro_pairs import compare
from retro_books import check, match, input_frame, sha, BEGIN, END

EXPECTED = [k+'-S'+s for k in ('CTRL','REF118','EARLY','NOPEER','NEUTRAL','UNCOND')
            for s in '56']+[f'S{s}-{n}' for s in '56' for n in '123']


def table_set(root,view,ctrl,hashes):
    names = ['positions','dni','rate','best5_selected','trades']
    if not ctrl:
        names += ['orders','probes','ledger','decisions']
    out = {}
    for k in names:
        rec = view['artifacts'][k]
        hashes[rec['path']] = rec['sha256']
        out[k] = input_frame(root,rec)
    for k in ('vhod','vyhod'):
        out['trades'][k] = pd.to_datetime(out['trades'][k])
    return out


def describe(t,m,regime):
    daily,slices,d = rb.summarize(t['dni'],m,t['rate'],regime)
    tr,rest = rb.trades_slice(t['trades'],m)
    b = rb.bar_sums(t['positions'],d)
    match(b['fee'],daily['fees'],'fees')
    match(b['gap']+b['body']+b['div']-b['fee'],daily['net'],'money')
    match(tr['rest']+tr['top5'],daily['net'],'trades')
    deals = t['trades'].copy()
    deals = deals.loc[deals.vhod.dt.normalize().between(BEGIN,END)].copy()
    chosen = t['best5_selected']
    check(chosen.trade_id.is_unique and deals.trade_id.is_unique and
          set(chosen.trade_id)<=set(deals.trade_id),'W5')
    deals['rest'] = deals.rezultat.mask(deals.trade_id.isin(chosen.trade_id),0.)
    match(deals.rest.sum(),tr['rest'],'K')
    deals['date'] = deals.vhod.dt.normalize()
    summary = deals.groupby(['ticker','date']).agg(first=('vhod','min'),net=('rezultat','sum'),rest=('rest','sum'))
    dd = list(daily['drawdowns'].values())
    book = dict(net=daily['net'],X=daily['excess'],K=tr['rest'],tr=tr['n'],
        sync_loss=daily['sync_loss'],dd=sum(v['dd'] for v in dd),sync_dd=sum(v['sync'] for v in dd),
        slices={**slices,**rest},**{k:b[k] for k in ('gap','gapnight','fee','div','body')})
    return book,dict(daily=daily,trades=tr,bars=b),summary,deals


def counts(values):
    out = []
    for lo,hi in ((2015,2018),(2019,2021)):
        sub = [(t,d.date()) for t,d in values if lo<=d.year<=hi]
        out.extend([len({d for _,d in sub}),len({t for t,_ in sub})])
    return out


def ledger_map(frame,reason,route=None):
    rows = frame[frame.reason==reason]
    if route:
        rows = rows[rows.route==route]
    return {(r.ticker,r.decision_time if reason!='entry' else r.timestamp):r for r in rows.itertuples()}


def overnight(trades,days=None):
    last = days.groupby("ticker").den.max() if days is not None else {}
    return {(r.ticker,r.vhod) for r in trades.itertuples()
            if (r.vyhod if pd.notna(r.vyhod) else last.get(r.ticker,r.vhod)).date()>r.vhod.date()}


def early_cost(t,trades,keys):
    day = t['dni'].loc[t['dni'].den.between(BEGIN,END)].copy()
    rates = t['rate'].set_index('date').rate.reindex(sorted(day.den.unique()))
    costs = rates*rates.index.to_series().diff().dt.days.fillna(1.)/365
    day['cost'] = day.den.map(costs)*day.eksp
    check(day.cost.notna().all(),'rate availability')
    grouped = {k:v.set_index('den').sort_index() for k,v in day.groupby('ticker')}
    values = []
    for r in trades.itertuples():
        if (r.ticker,r.vhod) in keys:
            active = grouped[r.ticker].loc[r.vhod.normalize():END if pd.isna(r.vyhod) else r.vyhod.normalize()]
            match(active.net.sum(),r.rezultat,'early daily vs deal')
            values.append(r.rezultat-active.cost.sum())
    check(len(values)==len(keys),'early deal count')
    return float(sum(values))


def swaps(t):
    proposals = {r.timestamp:json.loads(r.witness) for r in t['probes'].itertuples() if r.reason=='swap'}
    fill = ledger_map(t['ledger'],'entry','SWAP')
    return {r.decision_time:(k,proposals[r.decision_time]) for k,r in fill.items()}


def exits(t):
    entered = ledger_map(t['ledger'],'entry')
    sales = ledger_map(t['ledger'],'early_exit')
    return {k for k,r in entered.items() if (r.ticker,r.decision_time) in sales}


def overnight_effect(t,keys,trades,ref):
    gained,missed,gap_pos,gap_neg = [],[],[],[]
    b = t['positions']
    nights = {}
    for ticker,group in b.groupby('ticker'):
        gap = np.log(group.open/group.close.shift())
        new = group.den.ne(group.den.shift())
        nights[ticker] = pd.Series(gap[new].to_numpy(),index=pd.DatetimeIndex(group.loc[new,'vremya']))
    a = trades.set_index(['ticker','vhod'])
    r = ref.set_index(['ticker','vhod'])
    for k in sorted(keys):
        diff = float(a.at[k,'rezultat']-r.at[k,'rezultat'])
        series = nights[k[0]]
        use = series[(series.index>k[1])&(series.index<=(END+pd.Timedelta(days=1) if pd.isna(r.at[k,'vyhod']) else r.at[k,'vyhod']))]
        check(len(use)>0 and use.notna().all(),'observed overnight gap')
        (gained if diff>0 else missed).append(diff)
        gap_pos.extend(use[use>0])
        gap_neg.extend(use[use<0])
    return dict(gained=sum(gained),missed=sum(missed),gap_pos=sum(gap_pos),gap_neg=sum(gap_neg))


def counters(t):
    out = {}
    for key,clock,columns in [('ledger','timestamp',['route','reason']),('decisions','decision_time',['route','reason']),
                              ('orders','decision_time',['route','status']),('probes','timestamp',['kind','reason'])]:
        b = t[key]
        out[key] = {} if b.empty else {'/'.join(map(str,k)):int(v) for k,v in
            b.groupby([b[clock].dt.year]+[b[c] for c in columns]).size().items()}
    return out


def effects(k,data,rows,deals,details):
    s = k[:2]
    ref = 'REF118-'+s
    a = data[k]
    extra = {}
    if k[-1]=='1':
        one = set(ledger_map(a['ledger'],'entry','EARLY'))
        two = set(ledger_map(a['ledger'],'entry')) ^ set(ledger_map(data['NOPEER-'+s]['ledger'],'entry'))
        extra['early_X'] = early_cost(a,deals[k],one)
    elif k[-1]=='2':
        x,y = swaps(a),swaps(data['NEUTRAL-'+s])
        one = {v for v,_ in x.values() if (v[0],v[1].normalize()) not in rows[ref].index}
        shared = [d for d in x.keys()&y.keys() if x[d][1]['out']==y[d][1]['out']]
        two = {x[d][0] for d in shared if x[d][0][0]!=y[d][0][0]}
        details['swap'] = dict(both=len(shared),same_name=len(shared)-len(two),
            same_pool=sum(x[d][1]['P'].keys()==y[d][1]['P'].keys() for d in shared))
        joint = rows[k].join(rows[ref],how='outer',rsuffix='_ref')
        extra['replaced_net'] = float(joint.net[joint.first_ref.isna()].sum()-
                                      joint.net_ref[joint['first'].isna()].sum())
    else:
        one = exits(a)&overnight(deals[ref],data[ref]['dni'])
        two = exits(data['UNCOND-'+s])&overnight(deals[k],data[k]['dni'])
        effect = overnight_effect(data[ref],one,deals[k],deals[ref])
        extra.update(prevented=effect['gained']+effect['missed'],gap_ref=effect['gap_pos']+effect['gap_neg'])
        details['overnight'] = effect
        group = 0
        from fractions import Fraction
        for r in a['probes'].itertuples():
            if r.reason=='keep' and Fraction(json.loads(r.witness)['own'])<1:
                group += 1
        details['peer_veto'] = group
        for label in (k,ref,'UNCOND-'+s):
            b = data[label]
            details['nights_'+label] = dict(carried=len(overnight(deals[label],data[label]['dni'])),total=len(deals[label]),
                failed=int((b['probes'].reason=='sell').sum())-len(exits(b)))
    return dict(n1=counts(one),n2=counts(two),**extra)

def judge(k,b,e,m):
    st = k[:2]
    base = 'REF118-'+st
    a,r = b[k],b[base]
    required = {'1':['EARLY','NOPEER'],'2':['NEUTRAL'],'3':['UNCOND']}[k[-1]]
    checks = {'rest':a['K']>r['K']+rb.TOL,'nonempty':a['tr']>0 and r['tr']>0 and
              all(b[n+'-'+st]['tr']>0 for n in required+['CTRL'])}
    if k[-1] in '12':
        checks['excess'] = a['X']>r['X']+rb.TOL
    if k[-1]=='1':
        checks.update(early=b['EARLY-'+st]['X']>rb.TOL,active=e['early_X']>rb.TOL,
            peers=a['X']>b['NOPEER-'+st]['X']+rb.TOL)
    if k[-1]=='2':
        checks.update(replacement=e['replaced_net']>rb.TOL,
            neutral=a['X']>b['NEUTRAL-'+st]['X']+rb.TOL)
    if k[-1]=='3':
        checks.update(rest=a['K']>=r['K'],dd=abs(m[k]['prosadka_pct'])<abs(m[base]['prosadka_pct'])-rb.TOL,
            unconditional=a['X']>b['UNCOND-'+st]['X']+rb.TOL)
    supported = all(x>=y for key in ('n1','n2') for x,y in zip(e[key],[20,5,20,5]))
    status = 'INCONCLUSIVE' if not supported else 'PASS' if all(checks.values()) else 'FAIL'
    return dict(status=status,criteria=checks,primary=m[k]['primary_screen'],
                eligible=status=='PASS' and all(m[k]['primary_screen'].values()))


def analyze(root):
    hashes,views,metrics,books,details,rows,deals = {},{},{},{},{},{},{}
    prov = rb.read(root/'provenance.json')
    check(prov['provenance']['role']=='author' and prov['provenance']['round']=='C124','wrong archive')
    for p in (Path(__file__),rb.HERE/'retro_pairs.py',rb.HERE/'retro_books.py',
              rb.HERE.parent/'kartochki/C124.md',rb.HERE.parent/'kartochki/ANALIZ_C124.md'):
        hashes[p.name] = sha(p)
    hashes['provenance.json'] = sha(root/'provenance.json')
    event_path = root/'lifecycle.jsonl'
    hashes['lifecycle.jsonl'] = sha(event_path)
    for line in event_path.read_text().splitlines():
        item = json.loads(line)
        if item['status']!='SUCCESS':
            continue
        path = root/item['manifest']
        check(sha(path)==item['manifest_sha256'],'manifest')
        hashes[item['manifest']] = item['manifest_sha256']
        record = rb.read(path)
        key = item['name'].removeprefix('C124:')
        check(record['name']==item['name'] and key not in views,'record')
        views[key] = record['views']['normalized_cut_fullraw' if key.startswith('CTRL') else 'primary']
        metrics[key] = views[key]['metrics']
    check(list(views)==EXPECTED,'fixed 18')
    price = input_frame(root,views['REF118-S5']['artifacts']['positions'],['ticker','vremya','close'])
    regime = rb.regime(price)
    data = {}
    for key in EXPECTED:
        ctrl = key.startswith('CTRL')
        tables = table_set(root,views[key],ctrl,hashes)
        books[key],details[key],rows[key],deals[key] = describe(tables,metrics[key],regime)
        if not ctrl:
            details[key]['counts'] = counters(tables)
            if not key.startswith('REF118'):
                del tables['positions']
            data[key] = tables
    results,gate,pairs = {},{},{}
    for k in EXPECTED[-6:]:
        s = k[:2]
        details[k]['gate'] = rb.gates(metrics[k],metrics['CTRL-'+s],s)
        results[k] = effects(k,data,rows,deals,details[k])
        gate[k] = judge(k,books,results[k],metrics)
        for label in ('CTRL','REF118',*{'1':['EARLY','NOPEER'],'2':['NEUTRAL'],'3':['UNCOND']}[k[-1]]):
            pairs[k+'/'+label] = compare(rows[k].add_prefix('a_'),rows[label+'-'+s].add_prefix('b_'))
    return dict(books=books,effects=results,gate=gate,pairs=pairs,details=details,hashes=hashes)


def run(out,root):
    out.mkdir(exist_ok=False)
    with (out/'journal.jsonl').open('x') as stream:
        def log(status,**record):
            print(json.dumps(dict(status=status,**record)),file=stream,flush=True)
            os.fsync(stream.fileno())
        log('START',source=str(root),code=sha(Path(__file__)))
        try:
            result = analyze(root)
            path = out/'analysis.json'
            path.write_text(json.dumps(result,sort_keys=True,allow_nan=False))
            log('SUCCESS',sha256=sha(path))
        except BaseException as e:
            log('ERROR',error=str(e))
            raise


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    arg = parser.parse_args()
    run(arg.out,rb.RUN/'diap_c124_author_01'/'selected')
