"""Independent K839 current-loss release, only after full native validation."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
FINAL=('N','A','V','M','Q','K')
REFS=('XP','T0','C_J','L_J','D','R','F835','N','A','M','Q','K')


def main():
    audit=json.loads((OUT/'native_validation.json').read_text())
    assert audit['passed'] and len(audit['files'])==54 and all(row['passed'] for row in audit['gates'])
    ledger=pd.read_csv(BASE/'deep_836/ledger.csv',dtype={'block':str});personal={};days=[];checked=0;values=0
    paths=sorted(p for p in (BASE/'early_836').glob('*.npz') if not p.name.startswith(('bank_','query_','nuisance_')))
    assert len(paths)==54
    for path in paths:
        tag,block,h=path.stem.split('_');h=int(h)
        with np.load(path) as a,np.load(BASE/f'early_828/evaluate_{tag}_{block}_{h}.npz') as old,np.load(BASE/f'early_835/{path.name}') as previous:
            np.testing.assert_array_equal(a['query_s'],old['s']);np.testing.assert_array_equal(a['query_parent_LJ'],old['L_J'])
            forecasts={rule:old[rule] for rule in ('B','XP','T0','C_J','L_J','D','R')}
            forecasts['F835']=previous['forecasts'][1]
            forecasts.update(dict(zip(FINAL,a['forecasts'])))
            y=old['y'];mask=y>0;counts=mask.sum(axis=0);q={}
            table=ledger[(ledger.branch==tag)&(ledger.block==block)&(ledger.h==h)].set_index('rule')
            for rule,f in forecasts.items():
                assert sha256(np.ascontiguousarray(f,dtype='<f8').tobytes()).hexdigest()==table.loc[rule,'sha256']
                ratio=np.ones_like(y);ratio[mask]=y[mask]/f[mask];loss=ratio-np.log(ratio)-1;q[rule]=loss
                individual=[];rmse=[];mae=[]
                for j,name in enumerate(old['names']):
                    error=y[mask[:,j],j]-f[mask[:,j],j]
                    individual.append(np.mean(loss[mask[:,j],j]));rmse.append(np.sqrt(np.mean(error**2)));mae.append(np.mean(abs(error)))
                    if 'Q' not in block:personal[tag,h,str(name),rule]=individual[-1]/17
                for field,value in zip(('loss','rmse','mae'),(np.mean(individual),np.mean(rmse),np.mean(mae))):
                    np.testing.assert_allclose(value,table.loc[rule,field],atol=1e-11,rtol=1e-11)
                assert table.loc[rule,'n']==mask.sum()
                checked+=1;values+=f.size
            if 'Q' not in block:
                for ref in REFS:
                    gain=np.sum((q[ref]-q['V'])/(17*counts),axis=1)
                    np.testing.assert_allclose(gain.sum(),table.loc[ref,'loss']-table.loc['V','loss'],atol=1e-12)
                    days.extend(dict(branch=tag,block=block,h=h,control=ref,date=str(d),gain=float(v)) for d,v in zip(old['s'],gain))
    order=['branch','block','h','control','date']
    own=pd.DataFrame(days).sort_values(order).reset_index(drop=True)
    ref=pd.read_csv(BASE/'deep_836/days.csv',dtype={'block':str}).sort_values(order).reset_index(drop=True)
    pd.testing.assert_frame_equal(own[ref.columns],ref,atol=1e-11,rtol=1e-11,check_dtype=False)
    decisions=pd.read_csv(BASE/'deep_836/decision.csv');support=pd.read_csv(BASE/'early_836/support.csv',dtype={'block':str})
    for row in decisions.itertuples():
        sub=ledger[(ledger.branch==row.branch)&(ledger.h==row.h)]
        meta=support[(support.branch==row.branch)&(support.h==row.h)];wins=0;outer=0
        for st in meta.itertuples():
            a=sub[sub.block==st.block].set_index('rule')
            good=bool(st.active) and all(a.loc['V','loss']+1e-12<a.loc[k,'loss'] for k in REFS)
            good&=all(a.loc['V',field]<=a.loc[k,field] for field in ('rmse','mae') for k in ('XP','L_J'))
            if 'Q' in st.block:wins+=int(good)
            else:outer=int(good)
        names=sorted({key[2] for key in personal if key[:2]==(row.branch,row.h)})
        n=sum(all(personal[row.branch,row.h,name,'V']+1e-12<personal[row.branch,row.h,name,k] for k in REFS) for name in names)
        quarters=meta.block.str.contains('Q').sum();passed=int(wins*4>=quarters*3 and outer and n>=9)
        assert (wins,outer,n,passed)==(row.quarters,row.outer,row.names,row.passed)
    result=dict(ledger=checked,forecast_values_sha_verified=values,daily=len(days),decisions=len(decisions),passed=True)
    (OUT/'quality_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
