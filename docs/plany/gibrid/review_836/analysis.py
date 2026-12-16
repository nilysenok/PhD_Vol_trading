"""Independent fixed-forecast attribution; no new model or forecasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
RULES=('N','A','V','M','Q','K')

def check(name,rows,keys):
    actual=pd.read_csv(BASE/'deep_836'/name,dtype={'block':str,'capture':str})
    expected=pd.DataFrame(rows)
    actual=actual.sort_values(keys).reset_index(drop=True)
    expected=expected.sort_values(keys).reset_index(drop=True)
    assert list(actual)==list(expected),(name,list(actual),list(expected))
    for col in actual:
        if pd.api.types.is_numeric_dtype(expected[col]):
            np.testing.assert_allclose(actual[col],expected[col],atol=1.e-11,rtol=0.,err_msg=name+':'+col)
        else: assert actual[col].astype(str).equals(expected[col].astype(str)),(name,col)
    return len(actual)

def main():
    assert json.loads((OUT/'quality_validation.json').read_text())['passed']
    increments=[];profiles=[];action=[];states=[];coverage=[];concentration=[]
    for tag,block in [('full','2016'),('T2019','2018')]:
        query=np.load(BASE/f'early_836/query_{tag}_{block}.npz')
        nuisance=np.load(OUT/f'nuisance/nuisance_{tag}_{block}.npz')
        bank=np.load(BASE/f'early_836/bank_{tag}_{block}.npz')
        # Inputs and these independent nuisance snapshots already passed raw-source audits.
        coverage.append(dict(branch=tag,block=block,bank_origins=len(bank['s']),
          bank_captures=len(np.unique(bank['source_capture_utc'])),bank_levels=len(np.unique(bank['source_level'])),
          query_captures=len(np.unique(query['source_capture_utc'])),query_levels=len(np.unique(query['source_level'])),
          median_age=float(np.median(query['source_row_age_days'])),max_age=float(max(query['source_row_age_days'])),
          known_H=int(nuisance['stats'][...,12].sum()),query_name_rows=query['B'].size,
          median_ESS_V=float(np.median(nuisance['stats'][...,2])),median_mass_V=float(np.median(nuisance['stats'][...,7]))))
        for h in (1,5,22):
            a=np.load(BASE/f'early_836/{tag}_{block}_{h}.npz')
            old=np.load(BASE/f'early_828/evaluate_{tag}_{block}_{h}.npz')
            prior=np.load(BASE/f'early_835/{tag}_{block}_{h}.npz')
            y=old['y'];valid=y>0;w=np.broadcast_to(1/(17*valid.sum(0)),y.shape)
            forecasts=dict(zip(RULES,a['forecasts']))
            for k,(rule,f) in enumerate(forecasts.items()):
                b=np.log(f/old['L_J']);rho=y/old['L_J'];q=y/f
                ordinary=float(np.sum(w[valid]*(q[valid]-rho[valid]+b[valid])))
                # Normalize ratios separately within each origin and compare profile QLIKE.
                prof=0.;scale=0.
                for d in range(len(y)):
                    take=valid[d];ww=w[d,take];W=ww.sum()
                    if W==0:continue
                    R=np.dot(ww,rho[d,take])/W;Q=np.dot(ww,q[d,take])/W
                    prof+=float(np.dot(ww,np.log((rho[d,take]/R)/(q[d,take]/Q))))
                    scale+=W*(Q-R-np.log(Q/R))
                np.testing.assert_allclose(ordinary,prof+scale,atol=1.e-12,rtol=0)
                profiles.append(dict(branch=tag,block=block,h=h,rule=rule,grouping='s',ordinary=ordinary,profile=prof,scale=scale))
                action.append(dict(branch=tag,block=block,h=h,rule=rule,fitted_names=int(a['fitted'][k].sum()),
                  query_name_rows=y.size,issued_known=int(a['query_common_known'].sum()),at_cap=int((abs(b)>.5-1.e-12).sum()),
                  up=int((b>1.e-12).sum()),down=int((b< -1.e-12).sum())))
            for G,F in [('A','N'),('V','A'),('V','K'),('V','M')]:
                b=np.log(forecasts[G][valid]/forecasts[F][valid]);r=y[valid]/forecasts[F][valid];ww=w[valid]
                gain=float(np.dot(ww,(r-1)*b));cost=float(np.dot(ww,r*(np.exp(-b)-1+b)))
                delta=float(np.dot(ww,r*(np.exp(-b)-1)+b))
                np.testing.assert_allclose(delta,cost-gain,atol=1.e-12,rtol=0);assert cost>=-1.e-13
                increments.append(dict(branch=tag,block=block,h=h,pair=G+'_minus_'+F,linear_gain=gain,convex_cost=cost,ordinary_delta=delta))
            refs={r:old[r] for r in ('XP','T0','C_J','L_J','D','R')};refs['F835']=prior['forecasts'][1]
            refs.update({r:forecasts[r] for r in ('N','A','M','Q','K')})
            for control,f in refs.items():
                q=y/forecasts['V'];r=y/f;gain=np.zeros_like(y)
                gain[valid]=w[valid]*(r[valid]-q[valid]+np.log(q[valid]/r[valid]))
                daily=gain.sum(1);top=np.sort(daily)[::-1];total=float(daily.sum())
                concentration.append(dict(branch=tag,block=block,h=h,control=control,gain=total,positive_days=int((daily>0).sum()),
                  days=len(daily),top_day_gain=top[0],without_best_day=total-top[0],without_best_five=total-top[:5].sum()))
                if control not in ('L_J','A','M','Q','K','N'):continue
                for capture in np.unique(query['source_capture_utc']):
                    take=query['source_capture_utc']==capture
                    states.append(dict(branch=tag,block=block,h=h,control=control,capture=str(capture),origins=int(take.sum()),
                      assessed_origins=int(valid[take].any(1).sum()),positive_rows=int(valid[take].sum()),gain=float(gain[take].sum()),
                      first=str(old['s'][take][0]),last=str(old['s'][take][-1]),min_age=float(query['source_row_age_days'][take].min()),
                      max_age=float(query['source_row_age_days'][take].max())))
    counts={}
    for name,rows,keys in [('direction_cost.csv',increments,['branch','block','h','pair']),('profile_totals.csv',profiles,['branch','block','h','rule']),
      ('native_action.csv',action,['branch','block','h','rule']),('source_state.csv',states,['branch','block','h','control','capture']),
      ('source_coverage.csv',coverage,['branch','block']),('concentration.csv',concentration,['branch','block','h','control'])]:
        counts[name]=check(name,rows,keys)
    (OUT/'analysis_validation.json').write_text(json.dumps(dict(passed=True,tables=counts,new_forecasts=False),indent=2)+'\n')
    print('PASS independent fixed attribution:',counts)

if __name__=='__main__':main()
