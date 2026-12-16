"""Independent K833 horizon contract, frozen issue and M17 decision check."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]/'early_832'
RULES=('O832','D832','P832','C832','S832')


def main():
    training=json.loads(Path(__file__).with_name('training_validation.json').read_text())
    assert training['passed'] and training['tasks']==270
    paths=sorted(BASE.glob('issue_*.npz'));assert len(paths)==54
    ledger=pd.read_csv(BASE/'ledger.csv');personal={};values=0;allvalues=0;worst=0.;checked=0
    data={}
    for tag in ('full','T2019'):
        with np.load(BASE.parent/'early_830'/f'prefix_{tag}.npz') as raw:data[tag]={k:raw[k] for k in raw.files}
    for path in paths:
        tag,block,h=path.stem[len('issue_'):].split('_');h=int(h);hz=(1,5,22).index(h)
        with np.load(path) as a:
            pref=data[tag];at=np.searchsorted(pref['s'],a['s'])
            with np.load(BASE.parent/'early_828'/f'evaluate_{tag}_{block}_{h}.npz') as old:
                np.testing.assert_array_equal(a['f'],old['L_J'])
                np.testing.assert_array_equal(a['y'],old['y'])
            ratio=pref['b'][at]/a['f']
            prod=np.tanh((pref['mhat'][at,hz,None]*pref['uhat'][at,:,hz]-1)*ratio)
            cov=np.tanh(pref['chat'][at,:,hz]*ratio);direct=np.tanh((pref['dhat'][at,:,hz]-1)*ratio)
            zero=np.zeros_like(cov)
            for rule,u,v in zip(RULES,[zero,direct,prod,prod,zero],[zero,zero,zero,cov,cov]):
                x=np.concatenate([pref['z'][at],u[:,:,None],v[:,:,None]],axis=2)
                np.testing.assert_allclose(x,a[rule+'_x'],atol=1e-12,rtol=1e-12)
                beta=a[rule+'_beta'];shift=np.einsum('tij,ij->ti',x,beta)
                output=a['f']*np.exp(np.where(a['ok'],shift,0.))
                diff=abs(output-a[rule]);rel=diff/a[rule]
                assert diff.max()<=1e-11 and rel.max()<=1e-11
                worst=max(worst,float(rel.max()));values+=output.size
            y=a['y'];mask=y>0
            sub=ledger[(ledger.branch==tag)&(ledger.block.astype(str)==block)&(ledger.h==h)].set_index('rule')
            for rule in sub.index:
                f=a[rule];loss=[];rmse=[];mae=[]
                assert sha256(np.ascontiguousarray(f,dtype='<f8').tobytes()).hexdigest()==sub.loc[rule,'sha256']
                for j,name in enumerate(a['names']):
                    yy=y[:,j][mask[:,j]];ff=f[:,j][mask[:,j]];r=yy/ff
                    loss.append(np.mean(r-np.log(r)-1));rmse.append(np.sqrt(np.mean((yy-ff)**2)));mae.append(np.mean(abs(yy-ff)))
                    if 'Q' not in block:personal[tag,h,str(name),rule]=loss[-1]/17
                for field,value in zip(('loss','rmse','mae'),(np.mean(loss),np.mean(rmse),np.mean(mae))):
                    np.testing.assert_allclose(value,sub.loc[rule,field],atol=1e-11,rtol=1e-11)
                assert sub.loc[rule,'n']==mask.sum()
                allvalues+=f.size;checked+=1
    decisions=pd.read_csv(BASE/'decision.csv');support=pd.read_csv(BASE/'readiness.csv')
    for row in decisions.itertuples():
        sub=ledger[(ledger.branch==row.branch)&(ledger.h==row.h)]
        refs=[r for r in sub.rule.unique() if r not in RULES]+['O832','D832','P832']+(['S832'] if row.rule=='C832' else ['C832'])
        meta=support[(support.branch==row.branch)&(support.h==row.h)];wins=0;outer=0
        for st in meta.itertuples():
            a=sub[sub.block.astype(str)==str(st.block)].set_index('rule')
            good=bool(st.ready) and all(a.loc[row.rule,'loss']+1e-12<a.loc[k,'loss'] for k in refs)
            good&=all(a.loc[row.rule,f]<=a.loc[k,f] for f in ('rmse','mae') for k in ('XP','L_J'))
            if 'Q' in str(st.block):wins+=int(good)
            else:outer=int(good)
        names=list(data[row.branch]['names'])
        n=sum(all(personal[row.branch,row.h,str(name),row.rule]+1e-12<personal[row.branch,row.h,str(name),k] for k in refs) for name in names)
        q=meta.block.astype(str).str.contains('Q').sum()
        passed=int(wins*4>=q*3 and outer and n>=9)
        assert (wins,outer,n,passed)==(row.wins,row.outer,row.names,row.passed)
    result=dict(files=len(paths),new_forecasts=values,all_values_sha_verified=allvalues,max_relative_error=worst,ledger_rows=checked,decisions=len(decisions),passed=True)
    Path(__file__).with_name('issue_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
