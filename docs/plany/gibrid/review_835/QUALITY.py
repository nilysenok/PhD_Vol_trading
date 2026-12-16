"""Independent M17 quality and acceptance for frozen K834 forecasts."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
REFS=('XP','T0','C_J','L_J','D','R','C','S','M')


def main():
    verdict=json.loads(Path(__file__).with_name('validation.json').read_text());assert verdict['passed']
    ledger=pd.read_csv(BASE/'deep_835/ledger.csv');personal={};days=[];checked=0;values=0
    for path in sorted((BASE/'early_835').glob('*.npz')):
        tag,block,h=path.stem.split('_');h=int(h)
        with np.load(path) as a,np.load(BASE/'early_828'/f'evaluate_{tag}_{block}_{h}.npz') as old:
            forecast={r:old[r] for r in ('B','XP','T0','C_J','L_J','D','R')}
            forecast.update(dict(zip('CFSM',a['forecasts'])))
            y=old['y'];mask=y>0;n=mask.sum(axis=0);q={}
            table=ledger[(ledger.branch==tag)&(ledger.block.astype(str)==block)&(ledger.h==h)].set_index('rule')
            for rule,f in forecast.items():
                assert sha256(np.ascontiguousarray(f,dtype='<f8').tobytes()).hexdigest()==table.loc[rule,'sha256']
                ratio=np.ones_like(y);ratio[mask]=y[mask]/f[mask]
                loss=ratio-np.log(ratio)-1;q[rule]=loss
                squared=[];absolute=[];individual=[]
                for j,name in enumerate(old['names']):
                    error=y[mask[:,j],j]-f[mask[:,j],j]
                    squared.append(np.sqrt(np.mean(error**2)));absolute.append(np.mean(abs(error)))
                    individual.append(np.mean(loss[mask[:,j],j]))
                    if 'Q' not in block:personal[tag,h,str(name),rule]=individual[-1]/17
                for field,value in zip(('loss','rmse','mae'),(np.mean(individual),np.mean(squared),np.mean(absolute))):
                    np.testing.assert_allclose(value,table.loc[rule,field],atol=1e-11,rtol=1e-11)
                assert table.loc[rule,'n']==mask.sum()
                checked+=1;values+=f.size
            if 'Q' not in block:
                for ref in REFS:
                    gain=np.sum((q[ref]-q['F'])/(17*n),axis=1)
                    np.testing.assert_allclose(gain.sum(),table.loc[ref,'loss']-table.loc['F','loss'],atol=1e-12)
                    days.extend(dict(branch=tag,block=block,h=h,control=ref,date=str(d),gain=float(v)) for d,v in zip(old['s'],gain))
    order=['branch','block','h','control','date']
    actual=pd.read_csv(BASE/'deep_835/days.csv',dtype={'block':str}).sort_values(order).reset_index(drop=True)
    own=pd.DataFrame(days).sort_values(order).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,own,atol=1e-11,rtol=1e-11,check_dtype=False)
    decisions=pd.read_csv(BASE/'deep_835/decision.csv');support=pd.read_csv(BASE/'early_835/support.csv')
    for row in decisions.itertuples():
        sub=ledger[(ledger.branch==row.branch)&(ledger.h==row.h)]
        meta=support[(support.branch==row.branch)&(support.h==row.h)];wins=0;outer=0
        for st in meta.itertuples():
            a=sub[sub.block.astype(str)==str(st.block)].set_index('rule')
            good=bool(st.active) and all(a.loc['F','loss']+1e-12<a.loc[k,'loss'] for k in REFS)
            good&=all(a.loc['F',f]<=a.loc[k,f] for f in ('rmse','mae') for k in ('XP','L_J'))
            if 'Q' in str(st.block):wins+=int(good)
            else:outer=int(good)
        names=sorted({key[2] for key in personal if key[:2]==(row.branch,row.h)})
        n=sum(all(personal[row.branch,row.h,name,'F']+1e-12<personal[row.branch,row.h,name,k] for k in REFS) for name in names)
        q=meta.block.astype(str).str.contains('Q').sum();passed=int(wins*4>=q*3 and outer and n>=9)
        assert (wins,outer,n,passed)==(row.quarters,row.outer,row.names,row.passed)
    report=dict(ledger=checked,forecast_values_sha_verified=values,daily=len(days),decisions=len(decisions),passed=True)
    Path(__file__).with_name('quality_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':main()
