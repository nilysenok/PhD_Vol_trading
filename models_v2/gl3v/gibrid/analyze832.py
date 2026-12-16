"""Post-release identities on fixed early forecasts; no parameter selection."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .screen591 import ROOT

OUT=ROOT/'deep_832'
DATA=ROOT/'early_832'
PAIRS=(('C832','P832'),('S832','O832'),('C832','D832'),('C832','L_J'),('S832','L_J'))


def compare(y,g,f):
    good=y>0
    weights=good/(17*np.maximum(1,good.sum(0)))[None,:]
    r=np.divide(y,f,out=np.ones_like(y),where=good)
    ratio=np.log(g/f)
    A=np.sum(weights*np.divide(y,g,out=np.zeros_like(y),where=good),axis=1)
    B=np.sum(weights*np.divide(y,f,out=np.zeros_like(y),where=good),axis=1)
    W=weights.sum(1);logchange=np.sum(weights*ratio,axis=1)
    ordinary=A-B+logchange
    logab=np.log(np.divide(A,B,out=np.ones_like(A),where=B>0))
    profile=W*logab+logchange
    scale=A-B-W*logab
    linear=np.sum(weights*(r-1)*ratio,axis=1)
    cost=np.sum(weights*r*(np.expm1(-ratio)+ratio),axis=1)
    gain=linear-cost
    np.testing.assert_allclose(ordinary,profile+scale,atol=1e-11,rtol=1e-11)
    np.testing.assert_allclose(-ordinary,gain,atol=1e-11,rtol=1e-11)
    person=np.sum(weights*(r*(-np.expm1(-ratio))-ratio),axis=0)
    return ordinary,profile,scale,linear,cost,person


def main():
    # Identities are evaluated only after independent release certification.
    validation=json.loads((ROOT/'review_832/issue_validation.json').read_text())
    assert validation['passed']
    summary=[];days=[];nuisance=[];direction=[]
    ledger=pd.read_csv(DATA/'ledger.csv',float_precision='round_trip')
    for tag,yr in [('full',2016),('T2019',2018)]:
        for h in (1,5,22):
            d=np.load(DATA/f'issue_{tag}_{yr}_{h}.npz')
            good=d['y']>0;weights=good/(17*np.maximum(1,good.sum(0)))[None]
            relative=np.divide(d['y'],d['L_J'],out=np.ones_like(d['y']),where=good)
            for rule in ('O832','D832','P832','C832','S832'):
                action=np.log(d[rule]/d['L_J'])
                meanb=float((weights*action).sum());meanr=float((weights*relative).sum())
                line=float((weights*(relative-1)*action).sum());level=(meanr-1)*meanb
                direction.append(dict(branch=tag,h=h,rule=rule,mean_logshift=meanb,mean_r=meanr,
                    linear=line,level=level,remaining_covariance=line-level))
            for own,parent in PAIRS:
                ordinary,profile,scale,linear,cost,personal=compare(d['y'],d[own],d[parent])
                gain=-ordinary;ranked=np.sort(gain)
                reference=ledger[(ledger.branch==tag)&(ledger.block==str(yr))&(ledger.h==h)].set_index('rule')
                np.testing.assert_allclose(ordinary.sum(),reference.loc[own,'loss']-reference.loc[parent,'loss'],atol=1e-11,rtol=1e-11)
                summary.append(dict(branch=tag,year=yr,h=h,rule=own,parent=parent,
                    ordinary=float(ordinary.sum()),profile=float(profile.sum()),scale=float(scale.sum()),
                    linear=float(linear.sum()),cost=float(cost.sum()),
                    positive_names=int((personal>1e-12).sum()),
                    best_day=float(gain.max()),without_best=float(gain.sum()-gain.max()),
                    without_best5=float(gain.sum()-ranked[-5:].sum())))
                for j,s in enumerate(d['s']):
                    days.append(dict(branch=tag,h=h,rule=own,parent=parent,s=str(s),ordinary=ordinary[j],
                        profile=profile[j],scale=scale[j],linear=linear[j],cost=cost[j]))
        cache=np.load(ROOT/f'early_830/prefix_{tag}.npz')
        now=pd.DatetimeIndex(cache['s']).year==yr
        use=now&cache['complete'];mask=use[:,None]&cache['ok']
        for k,h in enumerate((1,5,22)):
            actual=cache['error'][:,:,k][mask];prediction=cache['chat'][:,:,k][mask]
            base=float((actual*actual).mean());mse=float(((prediction-actual)**2).mean())
            nuisance.append(dict(branch=tag,year=yr,h=h,n=int(mask.sum()),
                zero_mse=base,predicted_mse=mse,mse_gain=base-mse,
                bias_warning='residual product is not identified conditional covariance'))
    for name,rows in [('comparison',summary),('days',days),('nuisance',nuisance),('direction',direction)]:
        path=OUT/(name+'.csv')
        contents=pd.DataFrame(rows).to_csv(index=False).encode()
        if '--check' in sys.argv:
            assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:f.write(contents)


if __name__=='__main__':main()
