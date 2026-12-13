"""Synthetic own-source markets; six observed H1 per day, exact old grouping."""
import copy,json
from pathlib import Path
import numpy as np
import pandas as pd


def make_market(api,days=None,*,n=290,omit=None,unit_valid=False):
    D=api['D']
    days=pd.bdate_range('2017-01-03',periods=n) if days is None else pd.DatetimeIndex(days)
    frames=[]
    for j,t in enumerate(D.TICKERS):
        rows=[]
        for k,day in enumerate(days):
            for i,hour in enumerate((9,10,12,13,16,17)):
                if omit is not None and (t,k,i)==omit:continue
                x=6*k+i
                # Deterministic trends and reversals; no market-derived coefficients.
                c=(100+j)*np.exp(.00055*x+.025*np.sin(x/(13+j%5)))
                if unit_valid and t=='IRAO':
                    # Strictly declining source before March2015; next original LONG starts later.
                    pivot=6*int(np.searchsorted(days.values,np.datetime64('2015-03-02')))
                    c=(100+j)*np.exp(-.001*min(x,pivot)+.00055*max(x-pivot,0)+.002*np.sin(x/(13+j%5)))
                o=c*np.exp(-.0003*np.cos(x/7))
                rows.append((t,day+pd.Timedelta(hours=hour),o,max(o,c)*1.002,min(o,c)*.998,c,1000.+j+x%11))
        frames.append(pd.DataFrame(rows,columns=['ticker','datetime','open','high','low','close','volume']))
    h=pd.concat(frames,ignore_index=True)
    d=h.assign(date=h.datetime.dt.normalize()).groupby(['ticker','date'],sort=True).agg(
        open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum')).reset_index()
    idx=pd.Series(100*np.exp(.001*np.arange(len(days))),index=days)
    rate=pd.Series(0.,index=pd.date_range(days[0],days[-1]))
    return D.build_market(d,h,idx,mode='razrabotka',last=days[-1],rate=rate)


def bundle49(api,*,full=False,n=290,days=None,unit_valid=None):
    if full:days=pd.bdate_range('2014-01-02','2021-12-30')
    mk=make_market(api,days,n=n,unit_valid=full if unit_valid is None else unit_valid)
    event=mk.cal['D'][min(len(mk.cal['D'])-1,240)]
    svod=pd.DataFrame({'ticker':['AFLT'],'record':pd.to_datetime([event]),'dps':[.7],
        'announce':pd.to_datetime([None]),'godna':[1],'godna_korr':[1]})
    return api['R9'].Bundle(mk,mode='razrabotka',svod=svod),mk.rate


def wide49(api,n=12):
    dates=pd.bdate_range('2017-01-03',periods=n).values.astype('datetime64[D]')
    z=np.zeros((n,17));ones=np.ones((n,17),bool)
    return api['M'].Wide(dates,z.copy(),z.copy(),z.copy(),z.copy(),z.copy(),ones,scale=17/3)


def bind_writers(api,cel,monkeypatch):
    cel=Path(cel);cel.mkdir(exist_ok=True,parents=True)
    RUN=api['RUN'];monkeypatch.setattr(api['R'],'CEL',cel)
    for name,file in {'VOL49':'vol_krug49.json','SELECTION49':'selection49.csv',
        'OUTCOMES49':'outcomes49.json','CENSUS49':'terminal_census49.json'}.items():
        if hasattr(RUN,name):monkeypatch.setattr(RUN,name,cel/file)
    return cel


def physical8(api,cel,monkeypatch,*,blocked=(),run_id='synthetic49'):
    """Real receipt, source/input proof, ledger and sink, no validator substitutes."""
    cel=bind_writers(api,cel,monkeypatch);RUN=api['RUN']
    bundle,rate=bundle49(api,n=250)
    ledger=RUN.development_ledger49(bundle,rate,path=cel/'attempts49.jsonl',run_id=run_id)
    for i,pt in enumerate(api['G'].krug49()):
        ledger.started(pt.name)
        if i in blocked:
            record=real_unit_refusal(api)
            ledger.blocked_unit(pt.name,json.dumps(record,sort_keys=True))
        else:
            api['R'].save_series(cel/pt.name/'daily.parquet',wide49(api),wide49(api))
            ledger.assert_inputs(bundle,rate);ledger.completed(pt.name)
    status=RUN.outcomes49(ledger)
    (cel/'outcomes49.json').write_text(json.dumps(status,allow_nan=False))
    census={k:v for k,v in status.items() if k!='completed'};census['status']='TERMINAL_CENSUS_UNFINALIZED'
    (cel/'terminal_census49.json').write_text(json.dumps(census,allow_nan=False))
    return bundle,rate,ledger,status


def real_unit_refusal(api):
    mk=make_market(api,pd.to_datetime(['2015-01-19','2015-01-20','2015-01-21']))
    b=mk.bars['H4']['IRAO'];s=np.full(len(b.c),17/3)
    issues=api['U'].cash_issues44(b,s,'IRAO')
    if not issues:raise AssertionError('fixture must cross actual inherited unit boundary')
    i=issues[0]['bar_index'];keys=api['S12'].bar_keys(b)
    error=api['A48'].UnitRefusal48('unpriceable_actual_carry',{'ticker':'IRAO','issues':issues,
        'decision_key':int(keys[i]),'decision_day':str(b.day[i])})
    return api['A48'].validate_refusal48(error.record,require_context=True)


def selection_schema(api,status):
    """Actual public selection49 computes K/booleans, no fabricated accepted row."""
    pts=api['G'].krug49();rows=[]
    for i,p in enumerate(pts,1):
        if p.name not in status['completed_names']:continue
        rows.append(dict(num=i,name=p.name,fam=p.fam,sharpe=0.,sharpe_h1=0.,sharpe_h2=0.,sharpe_next=0.,
            admitted=False,wr_t=0.,mera_k=1.,K_k=(float('nan') if status['blocked_points'] else 1.),ret_k=0.,dd=0.,wr=0.,expo=0.,tpy_k=0.,
            lag_sharpe=1.,lag_ret_calendar=1.,lag_dd=1.,lag_wr_orig=1.))
    df=pd.DataFrame(rows)
    if not rows:
        df=pd.DataFrame(columns=['num','name','fam','sharpe','sharpe_h1','sharpe_h2','sharpe_next',
            'admitted','wr_t','mera_k','K_k','ret_k','dd','wr','expo','tpy_k',
            'lag_sharpe','lag_ret_calendar','lag_dd','lag_wr_orig'])
    orig={p.name:0. for p in pts if p.name in status['completed_names']}
    return api['PICK'].selection49(df,0.,orig_values=orig,outcomes=status)
