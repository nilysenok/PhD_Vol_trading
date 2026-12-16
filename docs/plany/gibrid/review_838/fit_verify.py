"""Independent historical fit/support only; never reads current target arrays."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import pandas as pd
from ordinary import objective,solve,design
from issue import issue
REPO=Path(__file__).resolve().parents[4];BASE=REPO/'docs/plany/gibrid';OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO));sys.path.insert(0,str(BASE/'review_837'))
from native_inputs import anchors

def same(x,y,tol=1.e-11):
    if np.asarray(x).dtype.kind in 'fc':np.testing.assert_allclose(x,y,atol=tol,rtol=tol,equal_nan=True)
    else:np.testing.assert_array_equal(x,y)

def selected_targets(frame,names,s,idx,h):
    y=np.full(len(s),np.nan);v=np.full(len(s),np.datetime64('NaT'),dtype='datetime64[D]')
    for j,name in enumerate(names):
        rows=np.flatnonzero(idx==j);a=frame.loc[frame.ticker==name].sort_values('date');d=a.date.to_numpy(dtype='datetime64[D]')
        position=np.searchsorted(d,s[rows]);assert (position+h<len(d)).all() and (d[position]==s[rows]).all()
        v[rows]=d[position+h];y[rows]=a.rv.to_numpy()[position+h]
        if name=='IRAO':assert not (v[rows]==np.datetime64('2015-01-20')).any()
    assert np.isfinite(y).all() and (y>0).all()
    return y,v

def main():
    from models_v2.gl3v.gibrid.input838 import guard
    guard(caller=REPO/'models_v2/gl3v/gibrid/fit838.py')
    from models_v2.gl3v.gibrid.input837 import frozen
    frozen(OUT/'input_validation.json');review=json.loads((OUT/'input_validation.json').read_text())
    assert review['passed'] and review['files']==54 and review['personal']==918
    for k in ('arrays_passed','masks_passed','D_passed','source_join','raw_past_pathreason','raw_hclock'):assert review[k]
    expected={row['file'] for row in review['artifacts']};folder=BASE/'early_838';assert {p.name for p in folder.glob('*.npz')}==expected
    for row in review['artifacts']:assert sha256((BASE/'early_838_inputs'/row['file']).read_bytes()).hexdigest()==row['sha256']
    manifest=json.loads((folder/'manifest.json').read_text())
    from models_v2.gl3v.gibrid.screen591 import source
    frames={tag:source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]};anchor={(tag,h):anchors(tag,h) for tag in frames for h in (1,5,22)}
    people=[];blocks=[];certs=[];artifacts=[];solvers=0;total=0;worst=0.;worstgrad=0.;parameter_error=0.
    for filename in sorted(expected):
        path=folder/filename;tag,block,htext=path.stem.split('_');h=int(htext)
        with np.load(path) as a,np.load(BASE/'early_838_inputs'/filename) as old:
            for k in old.files:same(a[k],old[k],tol=0)
            active=a['active'];ids=np.flatnonzero(active);selected=a['selected'] if len(ids)>=9 else np.zeros(len(a['train_s']),bool);take=np.flatnonzero(selected)
            same(take,a['fit_row_index']);same(selected,a['fit_selected']);same(a['fitted'],np.full(3,len(ids)>=9))
            same(a['beta_private'][:,~active],0);params={};raw_costs=[]
            y,rho,LJ=np.empty(0),np.empty(0),np.empty(0)
            if len(ids)>=9:
                s=a['train_s'][take];idx=a['train_i'][take];y,v=selected_targets(frames[tag],a['names'],s,idx,h)
                same(v,a['train_v'][take,(1,5,22).index(h)]);assert (v<a['cut']).all()
                axis,values=anchor[tag,h];positions=np.searchsorted(axis,s);assert (axis[positions]==s).all();LJ=values[positions,idx];rho=y/LJ
            same(y,a['historical_Y_from_B'],tol=1.e-14);same(LJ,a['historical_LJ'],tol=0);same(rho,a['historical_r'],tol=1.e-14)
            fields=list(a['certificate_fields'])
            for k,head in enumerate(('N','A','V')):
                width={'N':1,'A':4,'V':6}[head]
                if len(ids)>=9:
                    selected2,x,w,pen,D=design(a['train_z'][take],a['train_c'][take],a['train_q'][take],a['train_i'][take],a['train_s'][take],ids,head)
                    same(selected2,np.arange(len(take)));assert D==int(a['D']);same(w,a['weights'][take],tol=0);same(x,a['design_'+head],tol=0);same(pen,a['penalty_'+head],tol=0)
                    free=np.array([[0,int(j),c] for j in ids for c in range(3)]+[[1,-1,c] for c in range(width)]);same(free,a['free_index_'+head])
                    beta=a['beta_free_'+head];delta,g,H=objective(x,rho,w,pen,beta);ginf=float(abs(g).max());assert ginf<=1.e-11,(filename,head,ginf)
                    independent,ic=solve(x,rho,w,pen);own_g=objective(x,rho,w,pen,independent)[1]
                    err=float(np.linalg.norm(beta-independent));bound=(np.linalg.norm(g)+np.linalg.norm(own_g))/pen.min()
                    assert err<=bound+64*np.finfo(float).eps*(1+np.linalg.norm(beta)+np.linalg.norm(independent))/pen.min()
                    same(beta,independent);parameter_error=max(parameter_error,float(abs(beta-independent).max()));solvers+=1;worstgrad=max(worstgrad,ginf)
                    p=np.zeros((17,3));p[ids]=independent[:3*len(ids)].reshape(-1,3);params[head]=(p,independent[3*len(ids):])
                    primaryp=np.zeros((17,3));primaryp[ids]=beta[:3*len(ids)].reshape(-1,3);same(primaryp,a['beta_private'][k],tol=0)
                    gamma=np.zeros(6);gamma[:width]=beta[3*len(ids):];same(gamma,a['beta_shared'][k],tol=0)
                    cert=dict(zip(fields,a['certificate'][k]));values=dict(raw=delta+np.sum(w*rho),delta=delta,penalty=.5*np.sum(pen*beta**2),gradient_inf=ginf,gradient_l2=np.linalg.norm(g),objective_zero=np.sum(w*rho))
                    for key,value in values.items():same(value,cert[key])
                    for key in ('iterations','backtracks','overflow_trials'):assert cert[key]>=0 and cert[key]==int(cert[key])
                    raw_costs.append(values['raw'])
                else:
                    for name in ('design_','penalty_','beta_free_','free_index_'):assert a[name+head].size==0
                    assert np.isnan(a['certificate'][k]).all();same(a['beta_shared'][k],0);params[head]=(np.zeros((17,3)),np.zeros(width))
                certs.append(dict(branch=tag,block=block,h=h,rule=head,fitted=int(a['fitted'][k]),**dict(zip(fields,a['certificate'][k]))))
            if raw_costs:assert raw_costs[2]<=raw_costs[1]+1.e-10 and raw_costs[1]<=raw_costs[0]+1.e-10
            f,b,masks=issue(a['query_z'],a['query_c'],a['query_q'],a['q0'],a['query_LJ'],active,a['query_valid'],a['query_pathreason']==0,a['query_source_known'],params)
            error=abs(f-a['forecasts']);relative=error/a['forecasts'];assert error.max()<=1.e-11 and relative.max()<=1.e-11,(filename,error.max(),relative.max())
            same(b,a['uncapped']);same(np.clip(b,-.5,.5),a['capped'])
            for left,right in [('common_ready','common_ready'),('private_ready','private_ready'),('eligible','ready'),('common_only','common_only')]:same(a[left],masks[right])
            same(a['fallback'],~masks['ready']);same(a['private_cold'],~active)
            for j,name in enumerate(a['names']):
                ready=int(masks['ready'][:,j].sum());va=int((abs(np.log(f[2,:,j]/f[1,:,j]))>1.e-12).sum());vk=int((abs(np.log(f[2,:,j]/f[3,:,j]))>1.e-12).sum())
                people.append(dict(branch=tag,block=block,h=h,ticker=str(name),private_active=int(active[j]),rows=int(a['counts'][j]),ready=ready,different_VA=va,different_VK=vk,common_only=int(masks['common_only'][:,j].sum()),active=int(active[j] and ready>=22 and va>=22 and vk>=22)))
            count=sum(row['active'] for row in people[-17:]);blocks.append(dict(branch=tag,block=block,h=h,active_names=count,active=int(count>=9)))
            for key in a.files:
                value=a[key];desc=manifest['arrays'][path.stem][key];assert list(value.shape)==desc['shape'] and str(value.dtype)==desc['dtype'] and sha256(value.tobytes()).hexdigest()==desc['sha256']
            total+=f.size;worst=max(worst,float(relative.max()));artifacts.append(dict(file=filename,sha256=sha256(path.read_bytes()).hexdigest()))
        print('PASS independent fit',filename,flush=True)
    gates=[];table=pd.DataFrame(blocks)
    for (tag,h),group in table.groupby(['branch','h']):
        q=group.block.str.contains('Q');wins=int(group.loc[q,'active'].sum());n=int(q.sum());outer=int(group.loc[~q,'active'].item());gates.append(dict(branch=tag,h=int(h),quarters=wins,total_quarters=n,outer=outer,passed=int(wins*4>=n*3 and outer)))
    for name,rows,keys in [('personal',people,['branch','block','h','ticker']),('support',blocks,['branch','block','h']),('gate',gates,['branch','h']),('certificates',certs,['branch','block','h','rule'])]:
        own=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True);ref=pd.read_csv(folder/(name+'.csv'),dtype={'block':str}).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(own[ref.columns],ref,check_dtype=False,atol=1.e-11,rtol=1.e-11);own.to_csv(OUT/(name+'.csv'),index=False)
    assert solvers==144 and total==308040 and len(people)==918
    report=dict(passed=True,files=54,solvers=solvers,forecast_values=total,personal=918,gates=gates,max_relative_error=worst,max_parameter_error=parameter_error,max_free_gradient=worstgrad,
       raw_S01_selected_targets=True,canonical_h_anchor=True,independent_optimizer='root/trust-exact',currentY=False,quality=False,artifacts=artifacts)
    (OUT/'fit_validation.json').write_text(json.dumps(report,indent=2)+'\n');print('PASS independent838',solvers,'fits',total,'forecasts')

if __name__=='__main__':
    if '--fit-root-authorized' not in sys.argv:raise SystemExit('STOP: historical fit verifier needs explicit root authorization after complete primary export')
    main()
