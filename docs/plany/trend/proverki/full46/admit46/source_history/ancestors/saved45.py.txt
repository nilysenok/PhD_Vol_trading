"""Independent saved24 aggregate/eligibility/graph/neutral122 historical audit."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from own45_core import TICKERS
from own45_metrics import from_frame,metrics
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
RUN=Path('/tmp/trend45_run');CEL=RUN/'docs/plany/trend/cel'
BASE='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'
FLOOR=BASE.replace('wpa504p50','')
CANDIDATE=BASE.replace('+mf100e50','+ltce63q75+mf100e50')
SPEC={'G45A':((42,84),(50,75)),'G45B':((50,60),(2,4)),'G45C':((10,20),(50,75))}
START=pd.Timestamp('2015-01-05');END=pd.Timestamp('2021-12-30');READS=[]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _calendar_token_equal(expected,stored):
    return ('%.10g'%float(expected))==('%.10g'%float(stored))


def name(f,x,y,suffix):
    token=f'ltce{x}q{y}' if f=='G45A' else 'ltce63q75'+(f'+ove{x}q{y}' if f=='G45C' else '')
    stem=BASE[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    if f=='G45B':stem=stem.replace('wpa504p50top3wS50',f'wpa504p{x}top{y}wS50')
    return stem+suffix



def read_path(path):
    path=Path(path)
    if '/vorota/' in str(path) or any(t in str(path).lower() for t in ('heldout','test_locked','/fwd/')):raise PermissionError('saved gate/heldout forbidden')
    filt=[('date','>=',START),('date','<',pd.Timestamp('2021-12-31'))]
    q=pd.read_parquet(path,filters=filt)
    if not len(q) or pd.Timestamp(q.date.max())>END or pd.Timestamp(q.date.min())<START:raise ValueError('saved bounds')
    if q.duplicated(['date','ticker']).any() or set(q.ticker)!=set(TICKERS):raise ValueError('saved coverage/duplicates')
    if not np.isfinite(q[['pos','g_close','g_next','cost','entries','scale']].to_numpy(float)).all():raise ValueError('saved nonfinite')
    READS.append({'path':str(path),'filters':str(filt),'min':str(q.date.min()),'max':str(q.date.max()),'sha256':sha(path)})
    return q


def read(n):return read_path(CEL/n/'daily.parquet')


def _historical_path(path):
    """U6 consumes only actual historical exposure and net, never ticker scale."""
    path=Path(path)
    if '/vorota/' in str(path) or any(t in str(path).lower() for t in ('heldout','test_locked','/fwd/')):raise PermissionError('historical gate/heldout forbidden')
    filt=[('date','>=',START),('date','<',pd.Timestamp('2021-12-31'))]
    fields=['date','ticker','pos','g_close','cost']
    q=pd.read_parquet(path,filters=filt,columns=fields)
    if not len(q) or pd.Timestamp(q.date.max())>END or pd.Timestamp(q.date.min())<START:raise ValueError('historical bounds')
    if q.duplicated(['date','ticker']).any() or set(q.ticker)!=set(TICKERS):raise ValueError('historical coverage/duplicates')
    if not np.isfinite(q[['pos','g_close','cost']].to_numpy(float)).all():raise ValueError('historical nonfinite')
    READS.append({'path':str(path),'filters':str(filt),'columns':fields,'min':str(q.date.min()),'max':str(q.date.max()),'sha256':sha(path)})
    return q


def daily(q):
    live=q.assign(live=abs(q.pos)>0).groupby('date').live.max()
    net=(q.g_close-q.cost).groupby(q.date).sum()/17
    return pd.DataFrame({'live':live,'net':net})


def historical(q):
    wh=pd.read_csv(ROOT/'docs/plany/trend/cel/vorota.csv',usecols=['num','s4'])
    if len(wh)!=124 or wh.num.tolist()!=list(range(1,125)):raise ValueError('current opening history changed')
    wh=wh[wh.num<=123]
    if len(wh)!=123:raise ValueError('historical cap123 changed')
    unique=wh.drop_duplicates('s4');a=daily(q);out=[]
    roots=[Path('/tmp/trend38_restored_development'),ROOT/'docs/plany/trend/cel',
           ROOT/'docs/plany/trend/cel/otkr_razrabotka',Path('/tmp/trend38_run/docs/plany/trend/cel')]
    for r in unique.itertuples():
        choices=[p/r.s4/'daily.parquet' for p in roots];found=next((p for p in choices if p.exists()),None)
        if found is None:raise FileNotFoundError('Historical development missing: '+r.s4)
        b=daily(_historical_path(found));aa,bb=a.align(b,join='inner')
        union=int((aa.live|bb.live).sum());overlap=float((aa.live&bb.live).sum()/union) if union else 0.
        corr=float(np.corrcoef(aa.net,bb.net)[0,1]) if min(aa.net.std(),bb.net.std())>0 else -1.
        out.append({'opening_first':int(r.num),'name':r.s4,'path':str(found),'common_days':overlap,'correlation':corr,'blocked':overlap>=.99 and corr>=.99})
    return {'cap':123,'distinct':len(unique),'comparisons':out,'blocked_by':[p for p in out if p['blocked']]}


def audit(rate):
    prior=(ROOT/'docs/plany/trend/cel/reestr.csv').read_bytes();after=(CEL/'reestr.csv').read_bytes()
    if sha(ROOT/'docs/plany/trend/cel/reestr.csv')!='02051cfe16d869df72899f1eaccb4a48e02b1da6a94992131e9a9c8bf47aa2a6' or not after.startswith(prior):raise ValueError('registry prefix changed')
    df=pd.read_csv(CEL/'reestr.csv',float_precision='round_trip');own=df[df.krug==45]
    if len(df)!=2601 or len(own)!=24 or own.num.tolist()!=list(range(2578,2602)):raise ValueError('registry count')
    expected=[(name(f,x,y,s),f,x,y,s) for s in ('+dv','') for f,(xx,yy) in SPEC.items() for x in xx for y in yy]
    if own.name.tolist()!=[p[0] for p in expected]:raise ValueError('descriptor grid/order')
    side=pd.read_csv(CEL/'selection45.csv',float_precision='round_trip',keep_default_na=False)
    if len(side)!=24 or set(side.name)!=set(own.name):raise ValueError('sidecar coverage')
    floor_q=read(FLOOR);floor=metrics(from_frame(floor_q),rate)['orig17']
    if floor!=51.882352941176464:raise ValueError('admission floor changed')
    base=read(BASE);comparison=metrics(from_frame(base),rate)['orig17']
    ctrl=json.loads((CEL/'control45.json').read_text())
    if ctrl['wr_orig']!=floor or ctrl['comparison_wr_orig']!=comparison or ctrl['sha256']!=sha(CEL/FLOOR/'daily.parquet') or ctrl['comparison_sha256']!=sha(CEL/BASE/'daily.parquet'):raise ValueError('control metadata mismatch')
    details=[];error=0.
    for n,f,x,y,suffix in expected:
        r=own[own.name==n].iloc[0];sc=side[side.name==n].iloc[0];q=read(n);series=from_frame(q)
        vals={k:metrics(series,rate,k) for k in ('full','h1','h2')};v=vals['full'];nxt=metrics(series,rate,'full','next')
        for key,col in [('full','sharpe'),('h1','sharpe_h1'),('h2','sharpe_h2')]:
            if vals[key]['sharpe']!=float(r[col]):raise ValueError('saved aggregate Sharpe mismatch '+n+' '+key)
        if nxt['sharpe']!=r.sharpe_next:raise ValueError('saved next Sharpe mismatch '+n)
        if not _calendar_token_equal(v['calendar_income_legacy'],r.ret_k):raise ValueError('saved ret_k serialization token mismatch '+n)
        for key,col in [('orig17','wr'),('active','wr_t'),('calendar_income_legacy','ret_k'),('dd','dd')]:
            error=max(error,abs(v[key]-float(r[col])))
        cols=['date','ticker','pos','g_close','cost'];aa=q[cols].sort_values(['date','ticker']).reset_index(drop=True);bb=base[cols].sort_values(['date','ticker']).reset_index(drop=True)
        dup=all(np.array_equal(aa[k],bb[k]) for k in cols)
        lag=[max(0.,(.92-v['sharpe'])/.92),max(0.,(14.8-v['calendar_income_legacy'])/14.8),max(0.,(abs(v['dd'])-28)/28),max(0.,(52.2-v['orig17'])/52.2)]
        admitted=bool(min(vals[k]['sharpe'] for k in vals)>0 and nxt['sharpe']>=.5*v['sharpe'])
        eligible=bool(admitted and min(vals[k]['sharpe'] for k in vals)>=.92 and v['calendar_income_legacy']>=14.8 and v['orig17']>=floor and not dup)
        if admitted!=bool(r.admitted) or eligible!=bool(sc.eligible) or bool(sc.orig_goals_met)!=(max(lag)==0):raise ValueError('saved eligibility mismatch '+n)
        for col,val in [('wr_orig',v['orig17']),('wr_t',v['active']),('mera_orig_k',max(lag)),('lag_sharpe',lag[0]),('lag_ret_calendar',lag[1]),('lag_dd',lag[2]),('lag_wr_orig',lag[3])]:error=max(error,abs(float(sc[col])-val))
        details.append({'name':n,'family':f,'x':x,'y':y,'suffix':suffix,'num':int(r.num),'metrics':vals,'next_metrics':nxt,'lags':lag,'measure':max(lag),'eligible':eligible,'exact_base_duplicate':dup})
    for p in details:
        edges=[a for a in details if a['family']==p['family'] and a['suffix']==p['suffix'] and ((a['x']!=p['x'])+(a['y']!=p['y'])==1)]
        if len(edges)!=2:raise ValueError('2x2 graph degree')
        p['neighbours']=[a['name'] for a in edges];p['K']=float(np.mean([p['measure']]+[a['measure'] for a in edges]))
        error=max(error,abs(float(side[side.name==p['name']].iloc[0].K_orig_k)-p['K']))
    if error>=1e-8:raise ValueError('aggregate/sidecar mismatch '+str(error))
    ordered={};overlaps={};selected={}
    for f in SPEC:
        choices=[p for p in details if p['family']==f and p['suffix']=='+dv' and p['eligible']];queue=[]
        while choices:
            low=min(p['K'] for p in choices);ties=[p for p in choices if p['K']==low or p['K']-low<.005]
            # Within a family all new descriptors have identical complexity.
            chosen=min(ties,key=lambda p:(-p['metrics']['full']['sharpe'],p['num']));queue.append(chosen);choices.remove(chosen)
        ordered[f]=[p['name'] for p in queue]
        for p in queue:
            ov=historical(read(p['name']));overlaps[p['name']]=ov
            if not ov['blocked_by']:selected[f]=p;break
    # Ordered reserves/none are returned; no guessed candidate is forced.
    ledger=[json.loads(line) for line in (CEL/'attempts45.jsonl').read_text().splitlines()]
    if len(ledger)!=48 or [r['status'] for r in ledger]!=['started','completed']*24 or [r['point_name'] for r in ledger[::2]]!=[p[0] for p in expected]:raise ValueError('attempt chronology/count')
    return {'prefix_exact':True,'registry_previous':2577,'registry_total':2601,'new_rows':24,'saved_own_barsim24':False,
            'control_orig17':floor,'comparison_C02_orig17':comparison,'sidecar_max_abs_error':error,'points':details,
            'ordered_dv_before_overlap':ordered,'overlap':overlaps,'selected':selected,'ledger_started':24,'ledger_completed':24,'reads':READS}
