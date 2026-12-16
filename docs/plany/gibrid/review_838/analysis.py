"""Independent fixed R1 attribution, only after complete independently checked quality."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from deep_math import profile,total_profile,components
BASE=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
RULES=('N','A','V','K');REFS=('XP','T0','C_J','L_J','D','R','F835','V837','N','A','K')

def check(name,rows,keys):
    actual=pd.read_csv(BASE/f'deep_838/{name}.csv',dtype={'block':str,'vintage':str});expected=pd.DataFrame(rows)
    actual=actual.sort_values(keys).reset_index(drop=True);expected=expected.sort_values(keys).reset_index(drop=True)
    assert list(actual)==list(expected),(name,list(actual),list(expected))
    for key in actual:
        if pd.api.types.is_numeric_dtype(expected[key]):np.testing.assert_allclose(actual[key],expected[key],atol=1.e-11,rtol=0,err_msg=name+':'+key)
        else:assert actual[key].astype(str).equals(expected[key].astype(str)),(name,key)
    return len(actual)

def main():
    assert json.loads((OUT/'quality_validation.json').read_text())['passed']
    summary=[];concentration=[];profiles=[];controls=[];costs=[];parts=[];borrowed=[];identities=[];clamps=[];coverage=[];states=[]
    artifacts=json.loads((OUT/'fit_validation.json').read_text())['artifacts']
    for item in artifacts:
        filename=item['file'];tag,block,htext=filename[:-4].split('_');h=int(htext)
        with np.load(BASE/f'early_838/{filename}') as a,np.load(BASE/f'early_828/evaluate_{filename}') as old,np.load(BASE/f'early_837/{filename}') as previous,np.load(BASE/f'early_835/{filename}') as old835:
            y=old['y'];parent=old['L_J'];valid=y>0;w=np.broadcast_to(1/(17*valid.sum(0)),y.shape)
            rho=np.ones_like(y);rho[valid]=y[valid]/parent[valid];f=dict(zip(RULES,a['forecasts']));eligible=a['eligible']
            t,j=np.where(eligible);delta=np.sum((a['query_q'][t]-a['q0'])*a['beta_shared'][2,4:6],axis=1)
            error=abs(a['uncapped'][2,t,j]-a['uncapped'][3,t,j]-delta);assert error.max(initial=0)<=1.e-11
            identities.append(dict(branch=tag,block=block,h=h,eligible=int(eligible.sum()),max_raw_identity_error=float(error.max(initial=0))))
            categories={'common_only':a['common_only'],'private':eligible&a['active'][None,:],'fallback':a['fallback']}
            assert np.all(sum(mask.astype(int) for mask in categories.values())==1)
            for k,rule in enumerate(RULES):
                b=np.log(f[rule]/parent);gain=np.zeros_like(y);gain[valid]=-w[valid]*(rho[valid]*np.expm1(-b[valid])+b[valid])
                for state,mask in categories.items():borrowed.append(dict(branch=tag,block=block,h=h,rule=rule,state=state,assessed_rows=int((mask&valid).sum()),issued_rows=int(mask.sum()),gain=float(gain[mask].sum())))
                if 'Q' in block:continue
                common,personal=components(a,k);np.testing.assert_allclose((common+personal)[eligible],a['uncapped'][k][eligible],atol=1.e-11,rtol=0)
                cap=b-common-personal;factor=w[valid]*(rho[valid]-1)
                gc=float(np.sum(factor*common[valid]));gp=float(np.sum(factor*personal[valid]));gcap=float(np.sum(factor*cap[valid]))
                cost=float(np.sum(w[valid]*rho[valid]*(np.exp(-b[valid])-1+b[valid])))
                parts.append(dict(branch=tag,block=block,h=h,rule=rule,shared_linear_gain=gc,private_linear_gain=gp,cap_linear_gain=gcap,convex_cost=cost,ordinary_delta=cost-gc-gp-gcap,
                  at_cap=int((abs(a['uncapped'][k][eligible])>.5).sum()),mean_abs_shared=float(abs(common[eligible]).mean()),mean_abs_private=float(abs(personal[eligible]).mean())))
                profiles.append(dict(branch=tag,block=block,h=h,rule=rule,grouping='s',**total_profile(y,parent,f[rule],w,valid)))
            if 'Q' in block:continue
            comparison={r:old[r] for r in ('XP','T0','C_J','L_J','D','R')};comparison.update(f,F835=old835['forecasts'][1],V837=previous['forecasts'][2])
            losses={r:float(np.sum(w[valid]*(y[valid]/comparison[r][valid]-np.log(y[valid]/comparison[r][valid])-1))) for r in ('V','L_J','F835','V837','N','A','K')}
            summary.append(dict(branch=tag,block=block,h=h,**losses))
            for G,F in [('A','N'),('N','L_J')]+[('V',ref) for ref in REFS]:
                b=np.log(comparison[G][valid]/comparison[F][valid]);r=y[valid]/comparison[F][valid];ww=w[valid]
                linear=float(np.sum(ww*(r-1)*b));cost=float(np.sum(ww*r*(np.exp(-b)-1+b)))
                costs.append(dict(branch=tag,block=block,h=h,pair=G+'_minus_'+F,linear_gain=linear,convex_cost=cost,ordinary_delta=cost-linear))
                if G=='V':controls.append(dict(branch=tag,block=block,h=h,control=F,**total_profile(y,comparison[F],f['V'],w,valid)))
            for d in range(len(y)):
                take=valid[d]
                if not take.any():continue
                result=profile(w[d,take],y[d,take]/f['K'][d,take],y[d,take]/f['V'][d,take],np.log(f['V'][d,take]/f['K'][d,take]))
                all_ready=bool(eligible[d,take].all());any_cap=bool((abs(a['uncapped'][2:4,d][:,take])>.5).any())
                if all_ready and not any_cap:assert abs(result['profile'])<=1.e-11
                clamps.append(dict(branch=tag,block=block,h=h,date=str(a['query_s'][d]),all_assessed_eligible=int(all_ready),any_pair_cap=int(any_cap),**result))
            common=a['train_common'];coverage.append(dict(branch=tag,block=block,h=h,m=int(a['m']),D=int(a['D']),data_weight=float(a['weights'].sum()),donor_vintages=len(np.unique(a['train_source_vintage'][common])),
              query_vintages=len(np.unique(a['query_source_vintage'])),median_age=float(np.median(a['query_source_observation_age'])),common_only=int(a['common_only'].sum()),fallback=int(a['fallback'].sum())))
            for ref in REFS:
                r=y[valid]/comparison[ref][valid];q=y[valid]/f['V'][valid];gain=np.zeros_like(y);gain[valid]=w[valid]*(r-q+np.log(q/r));daily=gain.sum(1);top=np.sort(daily)[::-1];total=float(daily.sum())
                concentration.append(dict(branch=tag,block=block,h=h,control=ref,gain=total,positive_days=int((daily>0).sum()),days=len(daily),top_day_gain=float(top[0]),without_best_day=total-top[0],without_best_five=total-top[:5].sum()))
                for vintage in np.unique(a['query_source_vintage']):
                    take=a['query_source_vintage']==vintage;states.append(dict(branch=tag,block=block,h=h,control=ref,vintage=str(vintage),issued_origins=int(take.sum()),assessed_origins=int(valid[take].any(1).sum()),positive_rows=int(valid[take].sum()),gain=float(gain[take].sum())))
    counts={}
    specs=[('summary',summary,['branch','block','h']),('concentration',concentration,['branch','block','h','control']),('profile_totals',profiles,['branch','block','h','rule']),('control_profiles',controls,['branch','block','h','control']),
      ('direction_cost',costs,['branch','block','h','pair']),('component_gain',parts,['branch','block','h','rule']),('borrowed_gain',borrowed,['branch','block','h','rule','state']),('query_identity',identities,['branch','block','h']),
      ('clamp_profiles',clamps,['branch','block','h','date']),('source_coverage',coverage,['branch','block','h']),('source_state',states,['branch','block','h','control','vintage'])]
    for name,rows,keys in specs:counts[name]=check(name,rows,keys)
    report=dict(passed=True,tables=counts,new_forecasts=False,component_cost_not_arbitrarily_allocated=True,raw_V_K_common_identity=True)
    (OUT/'analysis_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__=='__main__':main()
