"""Independent application of frozen coefficients and M17 losses."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]/'early_828'


def main():
    inputs=sorted(BASE.glob('issue_*.npz'));assert len(inputs)==54
    count=0;worst=0.
    for path in inputs:
        with np.load(path) as a:
            f,x,ok,q,xx=[a[k] for k in ('f','x','ok','q','xx')]
            new={k:f.copy() for k in 'QXS'}
            for d in range(len(f)):
                names=np.flatnonzero(ok[d])
                if len(names)<10:continue
                center=x[d,names].mean(axis=0)
                for j in names:
                    new['Q'][d,j]=f[d,j]*np.exp(sum(x[d,j]*q[j]))
                    new['X'][d,j]=f[d,j]*np.exp(sum((x[d,j]-center)*xx[j])/2)
                scale=sum(f[d,names])/sum(new['Q'][d,names])
                new['S'][d,names]=new['Q'][d,names]*scale
            for k,value in new.items():
                diff=abs(value-a[k]);relative=diff/abs(a[k])
                assert diff.max()<=1e-11 and relative.max()<=1e-11
                worst=max(worst,float(relative.max()));count+=value.size
    ledger=pd.read_csv(BASE/'ledger.csv');checked=0;allvalues=0;personal={}
    for path in sorted(BASE.glob('evaluate_*.npz')):
        tag,block,h=path.stem[len('evaluate_'):].split('_');h=int(h)
        with np.load(path) as a:
            y=a['y'];mask=y>0
            base_losses=[]
            for j in range(17):
                ratio=y[:,j][mask[:,j]]/a['B'][:,j][mask[:,j]]
                base_losses.append(np.mean(ratio-np.log(ratio)-1))
            sub=ledger[(ledger.branch==tag)&(ledger.block.astype(str)==block)&(ledger.h==h)].set_index('rule')
            for rule in ('B','XP','T0','C_J','L_J','D','R','Q','X','S'):
                f=a[rule];loss=[];rmse=[];mae=[]
                assert sha256(np.ascontiguousarray(f,dtype='<f8').tobytes()).hexdigest()==sub.loc[rule,'sha256']
                allvalues+=f.size
                for j in range(17):
                    yy=y[:,j][mask[:,j]];ff=f[:,j][mask[:,j]];ratio=yy/ff
                    loss.append(np.mean(ratio-np.log(ratio)-1))
                    rmse.append(np.sqrt(np.mean((yy-ff)**2)))
                    mae.append(np.mean(abs(yy-ff)))
                for field,value in zip(('loss','rmse','mae'),(np.mean(loss),np.mean(rmse),np.mean(mae))):
                    np.testing.assert_allclose(value,sub.loc[rule,field],atol=1e-11,rtol=1e-11)
                assert sub.loc[rule,'n']==mask.sum()
                if 'Q' not in block:
                    for j,name in enumerate(a['names']):personal[tag,h,str(name),rule]=(loss[j]-base_losses[j])/17
                checked+=1
    result=dict(forecast_values=count,all_values_sha_verified=allvalues,max_relative_error=worst,ledger_rows=checked,passed=True)
    groups=pd.read_csv(BASE/'groups.csv');support=pd.read_csv(BASE/'support.csv')
    decisions=pd.read_csv(BASE/'decision.csv');verified=0
    for row in decisions.itertuples():
        refs=['XP','T0','C_J','L_J','D','R']+([] if row.rule=='Q' else ['Q'])
        sub=ledger[(ledger.branch==row.branch)&(ledger.h==row.h)]
        meta=support[(support.branch==row.branch)&(support.h==row.h)]
        wins=0;outer=0
        for st in meta.itertuples():
            a=sub[sub.block.astype(str)==str(st.block)].set_index('rule')
            passed=bool(st.active) and all(a.loc[row.rule,'loss']+1e-12<a.loc[k,'loss'] for k in refs)
            passed&=all(a.loc[row.rule,field]<=a.loc[k,field] for field in ('mae','rmse') for k in ('XP','L_J'))
            if 'Q' in str(st.block):wins+=int(passed)
            else:outer=int(passed)
        g=groups[(groups.branch==row.branch)&(groups.h==row.h)&(groups.axis=='ticker')]
        names=0
        for name,a in g.groupby('key'):
            a=a.set_index('rule')
            for k in [row.rule,*refs]:
                np.testing.assert_allclose(personal[row.branch,row.h,str(name),k],a.loc[k,'dq'],atol=1e-11,rtol=1e-11)
            names+=int(all(personal[row.branch,row.h,str(name),row.rule]+1e-12<personal[row.branch,row.h,str(name),k] for k in refs))
        quarters=meta.block.astype(str).str.contains('Q').sum()
        passed=int(wins*4>=quarters*3 and outer and names>=9)
        assert (wins,outer,names,passed)==(row.wins,row.outer,row.names,row.passed)
        verified+=1
    result['decision_rows']=verified
    Path(__file__).with_name('issue_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
