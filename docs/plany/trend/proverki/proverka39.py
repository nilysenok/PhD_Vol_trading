"""Independent original17 selection and development-only overlap, no strategy run."""
import sys,csv,json,re,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path.insert(0,str(ROOT/'docs/plany/trend/proverki'))
import proverka38 as DEV
T=Path('/tmp/trend39_run/docs/plany/trend/cel')
BASIS=DEV.BASIS

def read_dev(name):
    paths=[T/name/'daily.parquet',Path('/tmp/trend38_run/docs/plany/trend/cel')/name/'daily.parquet',
           DEV.RESTORED/name/'daily.parquet',DEV.R.CEL/name/'daily.parquet',
           DEV.R.CEL/'otkr_razrabotka'/name/'daily.parquet']
    p=next(p for p in paths if p.exists())
    q=pd.read_parquet(p,filters=[('date','>=',pd.Timestamp('2015-01-05')),
                                  ('date','<',pd.Timestamp('2021-12-31'))])
    assert pd.Timestamp(q.date.max())<=pd.Timestamp('2021-12-30')
    return q

def wr(q):
    out=[];counts=[]
    for t in DEV.D.TICKERS:
        z=q[q.ticker==t];assert len(z)>=30
        live=abs(z.pos.values)>0;counts.append(int(live.sum()))
        out.append(round(100*float(((z.g_close-z.cost).values[live]>0).mean()),1) if live.any() else 0.)
    return float(np.mean(out)),float(np.mean([x for x,n in zip(out,counts) if n>0])),counts

def params(name):
    stem=name[:-3] if name.endswith('+dv') else name
    for kind,pattern in [('adx',r'\+adxe(14|28)q(20|25)\+'),('ema',r'\+em20a(14|28)z(15|25)e\+'),('clv',r'\+clve(1|3)q(50|75)\+')]:
        m=re.search(pattern,stem)
        if m:return kind,*map(int,m.groups())
    raise ValueError(name)

def run(output):
    df=pd.read_csv(T/'reestr.csv',float_precision='round_trip')
    side=pd.read_csv(T/'selection39.csv',float_precision='round_trip',keep_default_na=False)
    own=df[(df.krug==39)&df.name.str.endswith('+dv')]
    assert len(own)==12 and not own.fam.eq('G9C').any()
    base=read_dev(BASIS);control=wr(base)[0]
    points=[];series={};max_error=0.
    for r in own.itertuples():
        q=read_dev(r.name);series[r.name]=q
        original,active,counts=wr(q)
        lags=[max(0,(.92-r.sharpe)/.92),max(0,(14.8-r.ret_k)/14.8),max(0,(abs(r.dd)-28)/28),max(0,(52.2-original)/52.2)]
        cols=['date','ticker','pos','g_close','cost']
        a=q[cols].sort_values(['date','ticker']).reset_index(drop=True)
        b=base[cols].sort_values(['date','ticker']).reset_index(drop=True)
        duplicate=a.equals(b)
        eligible=bool(min(r.sharpe,r.sharpe_h1,r.sharpe_h2)>=.92 and r.sharpe_next>=.5*r.sharpe and r.ret_k>=14.8 and original>=control and not duplicate)
        points.append(dict(name=r.name,fam=r.fam,num=int(r.num),sharpe=r.sharpe,h1=r.sharpe_h1,h2=r.sharpe_h2,
                           wr_orig=original,wr_active=active,counts=counts,ret_calendar=r.ret_k,
                           mera_orig=max(lags),eligible=eligible,exact_base_duplicate=duplicate,params=params(r.name)))
    for p in points:
        kind,w,q=p['params'];hood=[x for x in points if x['params'][0]==kind and ((x['params'][1]!=w)+(x['params'][2]!=q)==1)]
        assert len(hood)==2
        p['K_orig']=float(np.mean([p['mera_orig']]+[x['mera_orig'] for x in hood]))
        saved=side[side.name==p['name']].iloc[0]
        assert bool(saved.eligible)==p['eligible']
        for field,key in [('wr_orig','wr_orig'),('mera_orig_k','mera_orig'),('K_orig_k','K_orig')]:
            max_error=max(max_error,abs(float(saved[field])-p[key]))
    assert max_error<1e-8
    with open('/tmp/trend38_opened_names.csv') as f:opened=list(csv.DictReader(f))
    chosen={};rejected=[];missing=[];comparisons={}
    for fam in ('G9A','G9B','G9D'):
        pool=[p for p in points if p['fam']==fam and p['eligible']]
        while pool:
            low=min(x['K_orig'] for x in pool)
            tie=[p for p in pool if p['K_orig']-low<.005 or p['K_orig']==low]
            p=min(tie,key=lambda x:(-x['sharpe'],x['num']));pool.remove(p)
            checked=[];seen=set()
            for old in opened:
                n=old['s4']
                if n in seen:continue
                seen.add(n)
                try:q=read_dev(n)
                except StopIteration:missing.append(n);continue
                checked.append(dict(opening=old['num'],name=n,**DEV.overlap(series[p['name']],q)))
            blocked=[x for x in checked if x['common_days']>=.99 and x['correlation']>=.99]
            comparisons[p['name']]={'checked':len(checked),'blocked':blocked,'top':sorted(checked,key=lambda x:-x['correlation'])[:5]}
            if blocked:rejected.append({'name':p['name'],'blocked':blocked});continue
            chosen[fam]=p['name'];break
    assert not missing
    out={'control_wr_orig':control,'points':points,'sidecar_max_error':max_error,
         'chosen':chosen,'rejected':rejected,'missing':missing,'overlap':comparisons}
    Path(output).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='points'},ensure_ascii=False,indent=2))

if __name__=='__main__':run(sys.argv[1])
