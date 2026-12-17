"""Independent839 historical fit/issue replay; no current target or quality reader."""
from pathlib import Path
from hashlib import sha256
from decimal import Decimal
import sys,json
import numpy as np
import pandas as pd
import mpmath as mp
from model import design,unpack,predict
from precision import solve_reference,evaluate,DIGITS
REPO=Path(__file__).resolve().parents[4];BASE=REPO/'docs/plany/gibrid';OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO));sys.path.insert(0,str(BASE/'review_838'));sys.path.insert(0,str(BASE/'review_837'))
from native_inputs import anchors
from fit_verify import selected_targets

def same(x,y,tol=1.e-11):
    if np.asarray(x).dtype.kind in 'fc':np.testing.assert_allclose(x,y,atol=tol,rtol=tol,equal_nan=True)
    else:np.testing.assert_array_equal(x,y)

def decode(a,head):
    assert int(a[head+'_beta_decimal_precision'])==40;strings=a[head+'_beta_decimal'];assert strings.dtype.kind=='U'
    values=[]
    for value in strings:
        d=Decimal(str(value));assert d.is_finite() and len(d.as_tuple().digits)<=40 and format(d,'E')==value
        values.append(d)
    return values

def main():
    from models_v2.gl3v.gibrid.input839 import guard
    guard(caller=REPO/'models_v2/gl3v/gibrid/fit839.py')
    from models_v2.gl3v.gibrid.input837 import frozen
    frozen(OUT/'input_validation.json');review=json.loads((OUT/'input_validation.json').read_text());assert review['passed'] and review['global_potential_passed']
    assert review['files']==54 and review['personal']==918 and all(r['potential'] for r in review['potential_gates'])
    expected={row['file'] for row in review['artifacts']};folder=BASE/'early_839';assert {p.name for p in folder.glob('*.npz')}==expected
    for row in review['artifacts']:assert sha256((BASE/'early_839_inputs'/row['file']).read_bytes()).hexdigest()==row['sha256']
    manifest=json.loads((folder/'manifest.json').read_text());control_review=json.loads((BASE/'review_838/fit_validation.json').read_text());controlhash={r['file']:r['sha256'] for r in control_review['artifacts']}
    from models_v2.gl3v.gibrid.screen591 import source
    frames={tag:source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]};anchor={(tag,h):anchors(tag,h) for tag in frames for h in (1,5,22)}
    people=[];blocks=[];certs=[];artifacts=[];solvers=0;total=0;worst=0.;worstgrad=0.;parameter_error=0.;expected_solves=0
    for filename in sorted(expected):
        path=folder/filename;tag,block,htext=path.stem.split('_');h=int(htext)
        assert sha256((BASE/'early_838'/filename).read_bytes()).hexdigest()==controlhash[filename]
        with np.load(path) as a,np.load(BASE/'early_839_inputs'/filename) as old,np.load(BASE/'early_838'/filename) as archived:
            for k in old.files:same(a[k],old[k],tol=0)
            C=archived['forecasts'][2];assert C.tobytes()==a['forecasts'][0].tobytes();cold=bool(a['global_cold']);rankpass=bool(a['rank_pass'])
            take=np.flatnonzero(a['selected']) if not cold else np.empty(0,int);same(a['fit_row_index'],take)
            y,LJ=np.empty(0),np.empty(0)
            if not cold:
                s=a['train_s'][take];idx=a['train_i'][take];y,v=selected_targets(frames[tag],a['names'],s,idx,h);same(v,a['train_v'][take,(1,5,22).index(h)])
                assert ((s<v)&(a['train_v'][take,2]<a['cut'])).all();axis,values=anchor[tag,h];positions=np.searchsorted(axis,s);assert (axis[positions]==s).all();LJ=values[positions,idx]
            same(y,a['historical_Y_from_B'],1.e-14);same(LJ,a['historical_LJ'],0);same(y/LJ if not cold else np.empty(0),a['historical_r'],1.e-14)
            rho=a['historical_r'];parameters={};raw_costs=[];fields=list(a['certificate_fields'])
            for k,head in enumerate(('I','S')):
                fitted=not cold and (head=='I' or rankpass);assert bool(a['fitted'][k])==fitted;expected_solves+=int(fitted);beta=decode(a,head)
                cert=dict(zip(fields,a['certificate'][k]))
                if fitted:
                    spec=design(a,head)
                    for key in ('x','pen','offsets','ids'):
                        stored={'x':'design_','pen':'penalty_','offsets':'offsets_','ids':'ids_'}[key]+head;same(spec[key],a[stored],0)
                    same(spec['weights'],a['weights'][take],0);same(spec['mu'],a['mu']);same(spec['nu'],a['nu']);same(spec['helmert'],a['helmert']);assert spec['D']==int(a['D'])
                    reference,problem,own_norm=solve_reference(spec['x'],rho,spec['weights'],spec['pen'])
                    raw,g,_=evaluate(problem,beta)
                    with mp.workdps(DIGITS):norm=float(max(abs(v) for v in g))
                    assert norm<=1.e-11
                    with mp.workdps(DIGITS):
                        difference=max(abs(mp.mpf(str(v))-r) for v,r in zip(beta,reference));zero=mp.fsum(w*r for w,r in zip(problem['w'],problem['r']));penalty=mp.fsum(p*mp.mpf(str(v))**2 for p,v in zip(problem['pen'],beta))/2
                        delta_value=float(raw-zero);gradient_l2=float(mp.sqrt(mp.fsum(v*v for v in g)))
                    assert float(difference)<=1.e-11,(filename,head,float(difference));parameter_error=max(parameter_error,float(difference));worstgrad=max(worstgrad,norm)
                    same(float(raw),cert['raw']);same(delta_value,cert['delta']);same(float(penalty),cert['penalty']);same(float(zero),cert['objective_zero']);same(norm,cert['gradient_inf'],1.e-15)
                    same(gradient_l2,cert['gradient_l2'],1.e-15)
                    for field in ('iterations','backtracks','overflow_trials'):assert cert[field]>=0 and cert[field]==int(cert[field])
                    parameters[head]=unpack(reference,spec,head);solvers+=1;raw_costs.append(float(raw))
                    assert a['parameter_source'][k]==head and a['certificate_scope'][k]==head
                else:
                    assert not beta and np.isnan(a['certificate'][k]).all()
                    for prefix in ('design_','penalty_','offsets_','ids_'):assert a[prefix+head].size==0
                    assert a['parameter_source'][k]==('COLD' if cold else 'I') and a['certificate_scope'][k]==('NONE' if cold else 'I_ONLY')
                certs.append(dict(branch=tag,block=block,h=h,rule=head,fitted=int(fitted),parameter_source=a['parameter_source'][k],certificate_scope=a['certificate_scope'][k],**cert))
            if len(raw_costs)==2:assert raw_costs[1]<=raw_costs[0]+1.e-10
            f=np.broadcast_to(a['query_LJ'],a['forecasts'].shape).copy();f[0]=C;uncap=np.full(f.shape,np.nan);capped=uncap.copy();private=np.full(a['private_component'].shape,np.nan);structural=np.full(a['query_LJ'].shape,np.nan)
            if not cold:
                I,im=predict(a,parameters['I']);S,sm=predict(a,parameters.get('S',parameters['I']));f[1]=I[0];f[2:]=S;uncap[1]=im['uncapped'][0];uncap[2:]=sm['uncapped'];capped[1]=im['capped'][0];capped[2:]=sm['capped'];private[0]=im['private_component'][0];private[1:]=sm['private_component'];structural=sm['structural_delta_contrast']
                for field in ('common_ready','private_ready','eligible','common_only','fallback'):same(im[field],a[field]);same(sm[field],a[field])
            error=abs(f-a['forecasts']);relative=error/a['forecasts'];assert error.max()<=1.e-11 and relative.max()<=1.e-11,(filename,error.max(),relative.max())
            for key,value in [('uncapped',uncap),('capped',capped),('private_component',private),('structural_delta_contrast',structural)]:same(value,a[key])
            for j,name in enumerate(a['names']):
                valid=a['private_ready'][:,j]&a['eligible'][:,j];si=int((valid&(abs(np.log(f[2,:,j]/f[1,:,j]))>1.e-12)).sum());sk=int((valid&(abs(np.log(f[2,:,j]/f[3,:,j]))>1.e-12)).sum())
                people.append(dict(branch=tag,block=block,h=h,ticker=str(name),private_active=int(a['active'][j]),rows=int(a['counts'][j]),ready=int(valid.sum()),different_SI=si,different_SK=sk,common_only=int(a['common_only'][:,j].sum()),active=int(rankpass and a['active'][j] and valid.sum()>=22 and si>=22 and sk>=22)))
            n=sum(row['active'] for row in people[-17:]);blocks.append(dict(branch=tag,block=block,h=h,active_names=n,active=int(n>=9)))
            for key in a.files:
                value=a[key];desc=manifest['arrays'][path.stem][key];assert list(value.shape)==desc['shape'] and str(value.dtype)==desc['dtype'] and sha256(value.tobytes()).hexdigest()==desc['sha256']
            total+=f.size;worst=max(worst,float(relative.max()));artifacts.append(dict(file=filename,sha256=sha256(path.read_bytes()).hexdigest()))
        print('PASS independent839 fit',filename,flush=True)
    gates=[];table=pd.DataFrame(blocks)
    for (tag,h),group in table.groupby(['branch','h']):
        quarter=group.block.str.contains('Q');wins=int(group.loc[quarter,'active'].sum());n=int(quarter.sum());outer=int(group.loc[~quarter,'active'].item());gates.append(dict(branch=tag,h=int(h),quarters=wins,total_quarters=n,outer=outer,passed=int(wins*4>=n*3 and outer)))
    for name,rows,keys in [('personal',people,['branch','block','h','ticker']),('support',blocks,['branch','block','h']),('gate',gates,['branch','h']),('certificates',certs,['branch','block','h','rule'])]:
        own=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True);ref=pd.read_csv(folder/(name+'.csv'),dtype={'block':str}).sort_values(keys).reset_index(drop=True);pd.testing.assert_frame_equal(own[ref.columns],ref,check_dtype=False,atol=1.e-11,rtol=1.e-11);own.to_csv(OUT/(name+'.csv'),index=False)
    verdict=json.loads((folder/'verdict.json').read_text());passed=all(g['passed'] for g in gates);assert verdict['actual_support_passed']==passed and verdict['currentY'] is False and verdict['quality'] is False
    assert verdict['C_forecasts_decoded'] is True and verdict['historical_selected_responses_read'] is True and verdict['old_coefficients_read'] is False
    assert verdict['next_phase']==('WAIT_INDEPENDENT_AND_SCORER_FREEZE' if passed else 'STOP_BEFORE_QUALITY')
    assert solvers==expected_solves==96 and total==308040 and len(people)==918
    report=dict(passed=True,files=54,solvers=solvers,forecast_values=total,personal=918,gates=gates,actual_support_passed=passed,max_relative_error=worst,max_parameter_error=parameter_error,max_free_gradient=worstgrad,raw_S01_selected_targets=True,canonical_h_anchor=True,decoded_decimal_certified=True,C_immutable_bitwise=True,
       historical_selected_responses_read=True,C_forecasts_decoded=True,old_coefficients_read=False,currentY=False,quality=False,independent_optimizer='root/mpmath55',artifacts=artifacts)
    (OUT/'fit_validation.json').write_text(json.dumps(report,indent=2)+'\n');print('PASS independent839',solvers,'fits',total,'forecasts support',passed)

if __name__=='__main__':
    if '--fit-root-authorized' not in sys.argv:raise SystemExit('STOP: complete primary839 artifacts and explicit root authorization required')
    main()
