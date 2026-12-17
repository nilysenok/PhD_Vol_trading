"""Pure primary/reference comparison on invented data, never historical arrays."""
import numpy as np
import pandas as pd
from . import reserve_reference as R
from models_v2.gl3v.gibrid import options_quality_math841 as P

def check():
    assert P.RULES==R.RULES and P.REFS==R.REFS
    y=.4+np.arange(19*17).reshape(19,17)/250
    y[0,0]=np.nan;y[:3,1]=0;y[4,2]=-1
    forecasts={r:np.full_like(y,.8+j/31) for j,r in enumerate(R.RULES)}
    axis=np.arange(np.datetime64('2015-01-05'),np.datetime64('2015-01-24'))
    rows,days,hashes=P.score([str(i) for i in range(17)],axis,True,y,forecasts,np.zeros_like(y,int))
    stats,groups=R.contributions(y.tolist(),{r:f.tolist() for r,f in forecasts.items()})
    for row in rows['ledger']:
        for field in ('loss','rmse','mae','n','zeros'):np.testing.assert_allclose(row[field],stats[row['rule']][field],rtol=0,atol=2e-14)
    for row in rows['groups']:
        if row['axis']=='ticker':np.testing.assert_allclose(row['dq'],groups[row['rule']][int(row['key'])],rtol=0,atol=2e-14)
    for rule in R.REFS:
        gain=sum(d['gain'] for d in days if d['control']==rule)
        np.testing.assert_allclose(gain,stats[rule]['loss']-stats['S841']['loss'],atol=2e-14,rtol=0)
    ledger=[];byname=[];support=[];expected={}
    for branch,n,outer in [('full',4,'2016'),('T2019',12,'2018')]:
        blocks=[f'{2015+i//4}Q{1+i%4}' for i in range(n)]+[outer]
        for h in (1,5,22):
            table={b:{r:dict(loss=2.,mae=2.,rmse=2.) for r in R.RULES} for b in blocks}
            group={r:[0.]*17 for r in R.RULES};group['S841']=[-1.]*9+[0.]*8
            flags={b:True for b in blocks}
            for b in blocks:table[b]['S841']=dict(loss=1.,mae=2.,rmse=2.)
            if h==5:flags[outer]=False
            if h==22:group[R.REFS[0]][0]=-2.
            expected[(branch,h)]=R.decision(blocks,outer,table,group,flags)
            for b in blocks:
                support.append(dict(branch=branch,h=h,block=b,active=flags[b]))
                ledger.extend(dict(branch=branch,h=h,block=b,rule=r,**values) for r,values in table[b].items())
            byname.extend(dict(branch=branch,h=h,axis='ticker',key=str(i),rule=r,dq=v) for r,values in group.items() for i,v in enumerate(values))
    assert len(ledger)==54*24==1296
    got=P.decisions(pd.DataFrame(ledger),pd.DataFrame(byname),pd.DataFrame(support))
    for actual in got.to_dict('records'):
        wanted=expected[(actual['branch'],actual['h'])]
        for key,value in wanted.items():assert actual[key]==value,(key,actual,wanted)
    return dict(passed=True,ledger_rows=1296,competitors=22,metric_rules=24,decisions=6,synthetic_only=True,currentY_reads=0,reference_artifact_reads=0)
if __name__=='__main__':print(check())
