"""Independent identities on already certified fixed K835 forecasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
PAIRS=(('C832','P832'),('S832','O832'),('C832','D832'),('C832','L_J'),('S832','L_J'))


def main():
    assert json.loads(Path(__file__).with_name('issue_validation.json').read_text())['passed']
    summary=[];directions=[];all_days=[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        for h in (1,5,22):
            with np.load(BASE/f'early_832/issue_{tag}_{yr}_{h}.npz') as raw:a={k:raw[k] for k in raw.files}
            y=a['y'];mask=y>0;w=mask/(17*mask.sum(axis=0))
            for rule in ('O832','D832','P832','C832','S832'):
                b=np.log(a[rule]/a['L_J']);rho=np.zeros_like(y);rho[mask]=y[mask]/a['L_J'][mask]
                mb=float(np.sum(w*b));mr=float(np.sum(w*rho));linear=float(np.sum(w*(rho-1)*b))
                level=(mr-1)*mb;cov=float(np.sum(w*(rho-mr)*(b-mb)))
                np.testing.assert_allclose(linear,level+cov,atol=1e-12)
                directions.append(dict(branch=tag,h=h,rule=rule,mean_logshift=mb,mean_r=mr,linear=linear,level=level,remaining_covariance=cov))
            for rule,parent in PAIRS:
                records=[];person=np.zeros(17)
                for d in range(len(y)):
                    use=mask[d];weights=w[d,use]
                    rho=y[d,use]/a[parent][d,use];q=y[d,use]/a[rule][d,use]
                    b=np.log(a[rule][d,use]/a[parent][d,use]);mass=sum(weights)
                    if mass:
                        ordinary=float(np.dot(weights,(q-np.log(q)-1)-(rho-np.log(rho)-1)))
                        aa=float(np.dot(weights,q));bb=float(np.dot(weights,rho))
                        profile=float(np.dot(weights,b)+mass*np.log(aa/bb));scale=ordinary-profile
                        linear=float(np.dot(weights,(rho-1)*b));cost=float(np.dot(weights,rho*(np.exp(-b)-1+b)))
                        normalized=float(np.dot(weights,(q/(aa/mass)-np.log(q/(aa/mass))-1)-(rho/(bb/mass)-np.log(rho/(bb/mass))-1)))
                        np.testing.assert_allclose(profile,normalized,atol=1e-12)
                        person[use]-=weights*((q-np.log(q)-1)-(rho-np.log(rho)-1))
                    else:ordinary=profile=scale=linear=cost=0.
                    np.testing.assert_allclose(ordinary,-linear+cost,atol=1e-12)
                    records.append((ordinary,profile,scale,linear,cost))
                    all_days.append(dict(branch=tag,h=h,rule=rule,parent=parent,s=str(a['s'][d]),ordinary=ordinary,profile=profile,scale=scale,linear=linear,cost=cost))
                rec=np.array(records);gain=-rec[:,0];sorted_gain=np.sort(gain)
                summary.append(dict(branch=tag,year=yr,h=h,rule=rule,parent=parent,**dict(zip(('ordinary','profile','scale','linear','cost'),rec.sum(axis=0))),positive_names=int(sum(person>1e-12)),best_day=float(max(gain)),without_best=float(sum(gain)-max(gain)),without_best5=float(sum(gain)-sum(sorted_gain[-5:]))))
    for name,rows,keys in [('comparison',summary,['branch','h','rule','parent']),('days',all_days,['branch','h','rule','parent','s']),('direction',directions,['branch','h','rule'])]:
        own=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
        reference=pd.read_csv(BASE/f'deep_832/{name}.csv').sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(own[reference.columns],reference,atol=1e-11,rtol=1e-11,check_dtype=False)
    nuisance=pd.read_csv(BASE/'deep_832/nuisance.csv')
    for row in nuisance.itertuples():
        with np.load(BASE/f'early_830/prefix_{row.branch}.npz') as pref:
            h=(1,5,22).index(row.h)
            mask=(pd.DatetimeIndex(pref['s']).year==row.year)&pref['complete']
            known=mask[:,None]&pref['ok']
            target=pref['error'][:,:,h][known];prediction=pref['chat'][:,:,h][known]
        assert row.n==len(target)
        zero=float(np.mean(target**2));mse=float(np.mean((prediction-target)**2))
        for field,value in [('zero_mse',zero),('predicted_mse',mse),('mse_gain',zero-mse)]:
            np.testing.assert_allclose(value,getattr(row,field),atol=1e-11,rtol=1e-11)
    result=dict(comparison=len(summary),days=len(all_days),direction=len(directions),nuisance=len(nuisance),passed=True)
    Path(__file__).with_name('analysis_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
