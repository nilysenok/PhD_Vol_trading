"""Independent TRAIN accounting from saved weights, not a strategy/model run."""
import io,json,hashlib,tarfile,math
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4];BASE=ROOT/'docs/plany/trend';T011=BASE/'t011'
START=pd.Timestamp('2015-01-05');END=pd.Timestamp('2021-12-30');SCALE=17/3
TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tape():
    p=Path('/tmp/retroC/TAPE.parquet')
    if p.exists():source=p
    else:
        with tarfile.open(BASE/'analiz/evidence/retroC.tar.gz') as tar:source=io.BytesIO(tar.extractfile('retroC/TAPE.parquet').read())
    q=pd.read_parquet(source,filters=[('day','<=',END),('book','=','S3h')],columns=['ticker','day','source_bar_start_label','c_real','o_real','div_aftertax','cm','xc'])
    assert pd.to_datetime(q.day).max()<=END and set(q.ticker)==set(TICKERS)
    return {t:g.sort_values('source_bar_start_label').reset_index(drop=True) for t,g in q.groupby('ticker')}
def recover(g,weight):
    assert len(weight)==len(g) and np.isfinite(weight).all() and (weight>=0).all()
    c,o,d=g.c_real.to_numpy(),g.o_real.to_numpy(),g.div_aftertax.to_numpy();s=weight*SCALE*g.cm.to_numpy();n=len(s)
    p=np.r_[0.,s[:-1]];pp=np.r_[0.,0.,s[:-2]];pp[1:]*=1-g.xc.to_numpy()[:-1]
    previous=np.r_[0.,p[:-1]];turn=abs(p-previous);entry=((p>0)&(previous==0))*abs(p)
    lr=np.r_[0.,np.log(c[1:]/c[:-1])];gap=np.r_[0.,np.log(o[1:]/c[:-1])]
    close=p*(lr+np.log1p(d/c));nxt=pp*(gap+np.log1p(d/o))+p*np.log(c/o);cost=.0005*turn
    days=pd.to_datetime(g.day).astype('datetime64[ns]');ds,ix=np.unique(days.to_numpy(),return_inverse=True);count=np.bincount(ix)
    aggregate=lambda x:np.bincount(ix,weights=x,minlength=len(ds))
    daily=pd.DataFrame(dict(date=ds,pos=aggregate(p)/count,g_close=aggregate(close),g_next=aggregate(nxt),cost=aggregate(cost),entries=aggregate(entry),scale=SCALE))
    trades=[];opened=None
    for i in range(n):
        if p[i]>0 and previous[i]==0:assert opened is None;opened=i
        if p[i]==0 and previous[i]>0:
            assert opened is not None
            trades.append(dict(entry=opened,end=i,net=float(np.sum(close[opened:i+1]-cost[opened:i+1]))/17*100,closed=True));opened=None
    if opened is not None:trades.append(dict(entry=opened,end=n-1,net=float(np.sum(close[opened:]-cost[opened:]))/17*100,closed=False))
    assert abs(sum(t['net'] for t in trades)-float(np.sum(close-cost))/17*100)<1e-10
    warm=pd.to_datetime(g.day)<START
    assert not np.any(p[warm]) and abs(float(np.sum((close-cost)[warm])))<1e-10
    return daily[daily.date>=START],trades
def run():
    source=tape();results=[]
    for npz in sorted(T011.glob('R*/[0-9][0-9][ABC].npz')):
        parquet=npz.with_suffix('.parquet');before={str(p):sha(p) for p in (npz,parquet)};weights=np.load(npz,allow_pickle=False);assert set(weights.files)==set(TICKERS)
        parts=[];trades=[]
        for t in TICKERS:
            q,tr=recover(source[t],weights[t]);parts.append(q.assign(ticker=t));trades.extend(dict(ticker=t,**x) for x in tr)
        got=pd.concat(parts,ignore_index=True).set_index(['date','ticker']).sort_index()
        saved=pd.read_parquet(parquet,filters=[('date','>=',START),('date','<=',END)]);saved['date']=pd.to_datetime(saved.date).astype('datetime64[ns]');saved=saved.set_index(['date','ticker']).sort_index()
        assert got.index.equals(saved.index),(npz,'daily keys')
        errors={k:float(np.max(abs(got[k]-saved[k]))) for k in ('pos','g_close','g_next','cost','entries','scale')}
        assert max(errors.values())<=1e-10,(npz,errors)
        closed=sorted([t for t in trades if t['closed']],key=lambda t:(-t['net'],t['ticker'],t['entry']));k=math.ceil(len(closed)*.05);top=sum(x['net'] for x in closed[:k])
        summary=dict(completed=len(closed),open_end=len(trades)-len(closed),top_n=k,top=top,closed=sum(x['net'] for x in closed),total=sum(x['net'] for x in trades))
        detail=npz.parent/'detail.json';reference='not available'
        if detail.exists():
            d=json.loads(detail.read_bytes())[npz.stem]['trade']
            for name in ('completed','open_end','top_n'):assert d[name]==summary[name],(npz,name,d[name],summary[name])
            for name in ('top','closed'):assert abs(d[name]-summary[name])<=1e-8,(npz,name,d[name],summary[name])
            reference='matched completed/open/top5 and net'
        assert before=={str(p):sha(p) for p in (npz,parquet)}
        results.append(dict(candidate=npz.stem,inputs=before,errors=errors,trades=summary,detail_comparison=reference))
    assert results,'no saved decisions found'
    archive=BASE/'proverki/round50/train/daily.tar.gz'
    with tarfile.open(archive) as tar:
        f=io.BytesIO(tar.extractfile('ROUND50_PRODUCER_ACTUAL/G50A-a2+dv.parquet').read())
    s4=pd.read_parquet(f,filters=[('date','>=',START),('date','<=',END)])
    assert s4.date.min()==START and s4.date.max()==END and set(s4.ticker)==set(TICKERS)
    ref=Path('/tmp/ROUND50_PRODUCER_ACTUAL/G50A-a2+dv.parquet');s4check='archive schema/bounds/17 finite'
    if ref.exists():
        original=pd.read_parquet(ref,filters=[('date','>=',START),('date','<=',END)])
        for q in (s4,original):q['date']=pd.to_datetime(q.date).astype('datetime64[ns]')
        pd.testing.assert_frame_equal(s4.sort_values(['date','ticker']).reset_index(drop=True),original.sort_values(['date','ticker']).reset_index(drop=True),check_exact=True);s4check='archive byte-value exact to accepted TRAIN saved S4'
    out=dict(status='PASS_INDEPENDENT_TRAIN_SAVED_WEIGHT_ACCOUNTING',candidates_checked=len(results),candidates=results,S4_TRAIN=s4check,max_daily_error=max(max(x['errors'].values()) for x in results),new_models=0,RAW_reads=0,MAIN_market_reads=0,scope='weights supplied; independently reconstruct money/daily/trade phases, not signals or order-reason causality')
    p=HERE/'RESULT.json';text=json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if p.exists() and p.read_text()!=text:
        history=HERE/'history';history.mkdir(exist_ok=True);old=history/(sha(p)+'.json')
        if not old.exists():old.write_bytes(p.read_bytes())
    p.write_text(text);print(out['status'],len(results),out['max_daily_error'],sha(p))
if __name__=='__main__':run()
