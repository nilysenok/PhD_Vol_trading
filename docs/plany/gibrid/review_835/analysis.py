"""Independent fixed-forecast decomposition, action and concentration tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]


def main():
    assert json.loads(Path(__file__).with_name('quality_validation.json').read_text())['passed']
    profiles=[];action=[]
    for tag,year in [('full',2016),('T2019',2018)]:
        for h in (1,5,22):
            with np.load(BASE/f'early_835/{tag}_{year}_{h}.npz') as a,np.load(BASE/f'early_828/evaluate_{tag}_{year}_{h}.npz') as old:
                y=old['y'];mask=y>0;weights=mask/(17*mask.sum(axis=0))
                for z,rule in enumerate('CFSM'):
                    f=a['forecasts'][z];ordinary=relative=scale=0.
                    for d in range(len(y)):
                        good=mask[d]
                        if not good.any():continue
                        w=weights[d,good];r=y[d,good]/old['L_J'][d,good];q=y[d,good]/f[d,good]
                        W=np.sum(w);A=np.sum(w*q);B=np.sum(w*r)
                        direct=np.sum(w*((q-np.log(q)-1)-(r-np.log(r)-1)))
                        qn=q/(A/W);rn=r/(B/W)
                        p=np.sum(w*((qn-np.log(qn)-1)-(rn-np.log(rn)-1)))
                        ordinary+=direct;relative+=p;scale+=A-B-W*np.log(A/B)
                    np.testing.assert_allclose(ordinary,relative+scale,atol=1e-11)
                    profiles.append(dict(branch=tag,block=str(year),h=h,rule=rule,grouping='s',ordinary=ordinary,profile=relative,scale=scale))
                    b=np.log(f/old['L_J']);rho=np.zeros_like(y);rho[mask]=y[mask]/old['L_J'][mask]
                    row=dict(branch=tag,block=str(year),h=h,rule=rule,queries=f.size,supported=int(a['stats'][:,:,7].sum()),at_cap=int(np.sum(abs(b)>.5-1e-12)),up=int(np.sum(b>1e-12)),down=int(np.sum(b< -1e-12)),median_ESS=float(np.median(a['stats'][:,:,z])),reference_F_median_mass=float(np.median(a['stats'][:,:,5])),observed_mean_rho=float(np.sum(weights*rho)),mean_mu=float(np.sum(weights*f/old['L_J'])))
                    action.append(row)
    for name,rows in [('profile_totals',profiles),('action',action)]:
        own=pd.DataFrame(rows);reference=pd.read_csv(BASE/f'deep_835/{name}.csv',dtype={'block':str})
        keys=['branch','block','h','rule'];own=own.sort_values(keys).reset_index(drop=True);reference=reference.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(own[reference.columns],reference,atol=1e-11,rtol=1e-11,check_dtype=False)
    days=pd.read_csv(BASE/'deep_835/days.csv',dtype={'block':str});rows=[]
    for (tag,block,h,control),a in days.groupby(['branch','block','h','control']):
        gain=a.gain.to_numpy();ordered=np.sort(gain)
        rows.append(dict(branch=tag,block=block,h=h,control=control,gain=float(sum(gain)),positive_days=int(sum(gain>0)),days=len(gain),top_day_gain=float(max(gain)),without_best_day=float(sum(gain)-max(gain)),without_best_five=float(sum(gain)-sum(ordered[-5:]))))
    own=pd.DataFrame(rows);reference=pd.read_csv(BASE/'deep_835/concentration.csv',dtype={'block':str});keys=['branch','block','h','control']
    pd.testing.assert_frame_equal(own.sort_values(keys).reset_index(drop=True)[reference.columns],reference.sort_values(keys).reset_index(drop=True),atol=1e-11,rtol=1e-11,check_dtype=False)
    result=dict(profile=24,action=24,concentration=len(rows),passed=True)
    Path(__file__).with_name('analysis_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
