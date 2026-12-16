"""Independent fixed forecasts only: source/mass/clamp/profile/direction attribution."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from source_inputs import Source,gate,BASE
OUT=Path(__file__).resolve().parent
RULES=('N','A','V','M','K')

def check(name,rows,keys):
    actual=pd.read_csv(BASE/f'deep_837/{name}.csv',dtype={'block':str,'vintage':str})
    expected=pd.DataFrame(rows);actual=actual.sort_values(keys).reset_index(drop=True);expected=expected.sort_values(keys).reset_index(drop=True)
    assert list(actual)==list(expected),(name,list(actual),list(expected))
    for key in actual:
        if pd.api.types.is_numeric_dtype(expected[key]):np.testing.assert_allclose(actual[key],expected[key],atol=1.e-11,rtol=0,err_msg=name+':'+key)
        else:assert actual[key].astype(str).equals(expected[key].astype(str)),(name,key)
    return len(actual)

def main():
    assert json.loads((OUT/'quality_validation.json').read_text())['passed'];gate();source=Source()
    profiles=[];increments=[];actions=[];coverage=[];concentration=[];states=[];summaries=[]
    for tag,block in [('full','2016'),('T2019','2018')]:
        for h in (1,5,22):
            a=np.load(BASE/f'early_837/{tag}_{block}_{h}.npz');old=np.load(BASE/f'early_828/evaluate_{tag}_{block}_{h}.npz')
            previous=np.load(BASE/f'early_835/{tag}_{block}_{h}.npz')
            y=old['y'];valid=y>0;w=np.broadcast_to(1/(17*valid.sum(0)),y.shape)
            forecasts=dict(zip(RULES,a['forecasts']));ready=a['stats'][...,10]==1;common=a['train_common']
            query=source.fields(a['query_s']);train=source.fields(a['train_s']);known=query['source_known']
            coverage.append(dict(branch=tag,block=block,h=h,native_rows=len(a['train_s']),donor_rows=int(common.sum()),
              donor_origins=len(np.unique(a['train_s'][common])),donor_vintages=len(np.unique(train['source_vintage'][common])),
              donor_q_states=len(np.unique(train['q'][common],axis=0)),query_origins=len(a['query_s']),source_known=int(known.sum()),
              query_vintages=len(np.unique(query['source_vintage'][known])),query_q_states=len(np.unique(query['q'][known],axis=0)),
              median_observation_age=float(np.median(query['source_observation_age'][known])),max_observation_age=int(query['source_observation_age'][known].max()),
              median_vintage_age=float(np.median(query['source_vintage_age'][known])),actual_ready=int(ready.sum()),query_name_rows=y.size))
            losses={}
            for k,(rule,f) in enumerate(forecasts.items()):
                b=np.log(f/old['L_J']);rho=y/old['L_J'];q=y/f
                ordinary=float(np.sum(w[valid]*(q[valid]-rho[valid]+b[valid])));profile=0.;scale=0.
                losses[rule]=float(np.sum(w[valid]*(q[valid]-np.log(q[valid])-1)))
                for d in range(len(y)):
                    take=valid[d];ww=w[d,take];W=ww.sum()
                    if W==0:continue
                    R=np.dot(ww,rho[d,take])/W;Q=np.dot(ww,q[d,take])/W
                    profile+=float(np.dot(ww,np.log((rho[d,take]/R)/(q[d,take]/Q))))
                    scale+=W*(Q-R-np.log(Q/R))
                np.testing.assert_allclose(ordinary,profile+scale,atol=1.e-12,rtol=0)
                profiles.append(dict(branch=tag,block=block,h=h,rule=rule,grouping='s',ordinary=ordinary,profile=profile,scale=scale))
                actions.append(dict(branch=tag,block=block,h=h,rule=rule,active_names=int((ready.sum(0)>=22).sum()),actual_ready=int(ready.sum()),
                  median_ESS=float(np.median(a['stats'][...,k][ready])),median_mass=float(np.median(a['mass'][k][ready])),
                  at_cap=int(a['capped'][k].sum()),up=int((b>1.e-12).sum()),down=int((b< -1.e-12).sum())))
            for G,F in [('A','N'),('V','A'),('V','M'),('V','K'),('N','L_J'),('V','L_J')]:
                g=forecasts[G];f=old['L_J'] if F=='L_J' else forecasts[F]
                b=np.log(g[valid]/f[valid]);r=y[valid]/f[valid];ww=w[valid]
                gain=float(np.dot(ww,(r-1)*b));cost=float(np.dot(ww,r*(np.exp(-b)-1+b)))
                delta=float(np.dot(ww,r*(np.exp(-b)-1)+b));assert cost>=-1.e-13
                np.testing.assert_allclose(delta,cost-gain,atol=1.e-12,rtol=0)
                increments.append(dict(branch=tag,block=block,h=h,pair=G+'_minus_'+F,linear_gain=gain,convex_cost=cost,ordinary_delta=delta))
            refs={r:old[r] for r in ('XP','T0','C_J','L_J','D','R')};refs['F835']=previous['forecasts'][1]
            refs.update({r:forecasts[r] for r in ('N','A','M','K')})
            for control,f in refs.items():
                q=y/forecasts['V'];r=y/f;gain=np.zeros_like(y)
                gain[valid]=w[valid]*(r[valid]-q[valid]+np.log(q[valid]/r[valid]))
                daily=gain.sum(1);top=np.sort(daily)[::-1];total=float(daily.sum())
                concentration.append(dict(branch=tag,block=block,h=h,control=control,gain=total,days=len(daily),positive_days=int((daily>0).sum()),
                  top_day_gain=float(top[0]),without_best_day=total-top[0],without_best_five=total-top[:5].sum()))
                for vintage in np.unique(query['source_vintage']):
                    take=query['source_vintage']==vintage
                    states.append(dict(branch=tag,block=block,h=h,control=control,vintage=str(vintage),issued_origins=int(take.sum()),
                      assessed_origins=int(valid[take].any(1).sum()),positive_rows=int(valid[take].sum()),gain=float(gain[take].sum())))
                if control in ('L_J','F835'):losses[control]=float(np.sum(w[valid]*(r[valid]-np.log(r[valid])-1)))
            row=dict(branch=tag,block=block,h=h,**{r:losses[r] for r in ('V','L_J','F835','N','A','M','K')})
            row.update({'V_minus_'+r:losses['V']-losses[r] for r in ('L_J','F835','N','A','M','K')});summaries.append(row)
    counts={}
    for name,rows,keys in [('summary',summaries,['branch','block','h']),('direction_cost',increments,['branch','block','h','pair']),
      ('profile_totals',profiles,['branch','block','h','rule']),('native_action',actions,['branch','block','h','rule']),
      ('source_state',states,['branch','block','h','control','vintage']),('source_coverage',coverage,['branch','block','h']),
      ('concentration',concentration,['branch','block','h','control'])]:counts[name]=check(name,rows,keys)
    result=dict(passed=True,tables=counts,new_forecasts=False,independent_source_parser=True)
    (OUT/'analysis_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

if __name__=='__main__':main()
