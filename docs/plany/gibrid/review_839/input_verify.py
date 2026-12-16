"""Independent839 metadata/rank only: no responses, coefficients or C forecast decoding."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[4];BASE=REPO/'docs/plany/gibrid';OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO));sys.path.insert(0,str(BASE/'review_838'));sys.path.insert(0,str(BASE/'review_837'))
from source_inputs import Source
from input_verify import physical,metadata as r1_metadata

def same(x,y):
    if np.asarray(x).dtype.kind in 'fc':np.testing.assert_allclose(x,y,atol=1.e-11,rtol=1.e-11,equal_nan=True)
    else:np.testing.assert_array_equal(x,y)

def rank_metadata(a,train):
    ids=np.flatnonzero(a['active']);m=len(ids)
    out=dict(mu=np.full((17,2),np.nan),nu=np.full((17,3),np.nan),helmert=np.zeros((m,max(0,m-1))),rank_pass=np.array(False),rank=np.array(0),required_rank=np.array(2*max(0,m-1)),reference=np.array(np.nan),tolerance=np.array(np.nan),
      nuisance_rank=np.array(0),augmented_rank=np.array(0),nuisance_singular_values=np.empty(0),augmented_singular_values=np.empty(0),residual_singular_values=np.empty(0),design_columns_I=np.array(0),design_columns_S=np.array(0),global_cold=np.array(m<9),potential=np.array(False))
    if m<9:return out
    take=np.flatnonzero(a['selected']);idx=a['train_i'][take];s=a['train_s'][take];z=a['train_z'][take];c=train['c'][take];q=train['q'][take]
    ni=np.bincount(idx,minlength=17);D=len(np.unique(s));w=np.array([D/(17*ni[j]) for j in idx]);same(w,a['weights'][take]);assert D==int(a['D'])
    mu=out['mu'];nu=out['nu']
    for j in ids:mu[j]=q[idx==j].mean(0);nu[j]=c[idx==j].mean(0)
    row=np.arange(m)[:,None];col=np.arange(1,m)[None,:];H=np.where(row<col,1.,np.where(row==col,-col,0.))/np.sqrt(col*(col+1))
    x=np.zeros((len(take),9*m));aa=3*m;kk=aa+m-1;dd=kk+3*(m-1);shared=dd+2*(m-1)
    for t,j in enumerate(idx):
        local=int(np.flatnonzero(ids==j)[0]);x[t,3*local:3*local+3]=z[t];x[t,aa:kk]=H[local]
        x[t,kk:dd]=np.outer(H[local],c[t]-nu[j]).ravel();x[t,dd:shared]=np.outer(H[local],(q[t]-mu[j])/2).ravel()
    x[:,shared:]=np.column_stack([np.ones(len(take)),c,q]);I=x[:,np.r_[np.arange(dd),np.arange(shared,9*m)]]*np.sqrt(w)[:,None];A=x[:,dd:shared]*np.sqrt(w)[:,None]
    augmented=np.linalg.svd(np.c_[I,A],compute_uv=False);reference=float(augmented[0]);assert np.isfinite(reference) and reference>0;tau=reference*1.e-12
    u,sing,vt=np.linalg.svd(I,full_matrices=False);keep=sing>tau
    coef=np.einsum('ir,rj->ij',vt[keep].T/sing[keep],np.einsum('nr,np->rp',u[:,keep],A,optimize=False),optimize=False)
    res=np.linalg.svd(A-np.einsum('ni,ip->np',I,coef,optimize=False),compute_uv=False);rank=int((res>tau).sum())
    out.update(helmert=H,rank_pass=np.array(rank==2*(m-1)),potential=np.array(rank==2*(m-1)),rank=np.array(rank),reference=np.array(reference),tolerance=np.array(tau),nuisance_rank=np.array(keep.sum()),augmented_rank=np.array((augmented>tau).sum()),
       nuisance_singular_values=sing,augmented_singular_values=augmented,residual_singular_values=res,design_columns_I=np.array(7*m+2),design_columns_S=np.array(9*m))
    return out

def main():
    from models_v2.gl3v.gibrid.input839 import guard
    guard(caller=REPO/'models_v2/gl3v/gibrid/screen839.py')
    prior=json.loads((BASE/'review_838/input_validation.json').read_text());fit=json.loads((BASE/'review_838/fit_validation.json').read_text())
    assert prior['passed'] and prior['files']==54 and prior['response_arrays_read'] is False
    expected={row['file'] for row in prior['artifacts']};folder=BASE/'early_839_inputs';assert {p.name for p in folder.glob('*.npz')}==expected
    inputhash={row['file']:row['sha256'] for row in prior['artifacts']};controlhash={row['file']:row['sha256'] for row in fit['artifacts']}
    controls=json.loads((BASE/'early_838/manifest.json').read_text());manifest=json.loads((folder/'manifest.json').read_text());source=Source();q0,_=source.q0()
    from models_v2.gl3v.gibrid.screen591 import source as raw_source
    frames={tag:raw_source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    people=[];blocks=[];artifacts=[];cache={};C_KEYS={'metadata838_sha256','immutable_C838_sha256','C838_forecasts_shape','C838_forecasts_dtype','C838_forecasts_sha256','C838_head_index'}
    for filename in sorted(expected):
        path=folder/filename;tag,block,htext=path.stem.split('_');h=int(htext)
        assert sha256((BASE/'early_838_inputs'/filename).read_bytes()).hexdigest()==inputhash[filename]
        assert sha256((BASE/'early_838'/filename).read_bytes()).hexdigest()==controlhash[filename] # bytes only; NEVER open C NPZ.
        with np.load(path) as a,np.load(BASE/'early_838_inputs'/filename) as old:
            forbidden={'train_r','historical_r','Y','rho','beta_private','beta_shared','beta_decimal','forecasts'};assert not (forbidden&set(a.files))
            for key in old.files:same(a[key],old[key])
            assert int(a['h'])==h and str(a['target_anchor'])==f'L_J_h{h}'
            period=pd.Period(block,freq='Q' if 'Q' in block else 'Y');same(a['cut'],np.array(period.start_time,dtype='datetime64[D]'))
            train=source.fields(a['train_s']);query=source.fields(a['query_s']);same(q0,a['q0'])
            for prefix,data in [('train',train),('query',query)]:
                for key,value in data.items():same(value,a[prefix+'_'+key])
            idx=a['train_i'];s=a['train_s'];unique,inverse=np.unique(s,return_inverse=True);past,dates=physical(frames[tag],a['names'],unique)
            same(past[inverse,idx]==0,a['train_pathvalid']);same(dates[inverse,idx],a['train_v']);v=a['train_v'];assert ((s<v[:,0])&(v[:,0]<v[:,1])&(v[:,1]<v[:,2])&(v[:,2]<a['cut'])).all()
            reason,_=physical(frames[tag],a['names'],a['query_s']);same(reason,a['query_pathreason']);common=(past[inverse,idx]==0)&train['source_known'];same(common,a['train_common'])
            r1=r1_metadata(idx,s,a['train_z'],train['c'],train['q'],train['source_vintage'],common,a['query_z'],query['c'],query['q'],query['source_known'],reason,a['query_LJ'],a['query_valid'])
            for key,value in r1.items():same(value,a[key])
            fingerprint=sha256(b''.join(np.asarray(value).tobytes() for value in [s,idx,a['train_z'],train['c'],train['q'],a['active'],a['selected'],a['weights']])).hexdigest()
            key=tag,block
            if key not in cache:cache[key]=(fingerprint,rank_metadata(a,train))
            else:assert cache[key][0]==fingerprint,'joint-h rank cache requires exact feature identity'
            extra=cache[key][1]
            assert set(a.files)==set(old.files)|set(extra)|C_KEYS
            for name,value in extra.items():same(value,a[name])
            same(str(a['metadata838_sha256']),inputhash[filename]);same(str(a['immutable_C838_sha256']),controlhash[filename]);desc=controls['arrays'][path.stem]['forecasts']
            same(a['C838_forecasts_shape'],np.array(desc['shape']));same(str(a['C838_forecasts_dtype']),desc['dtype']);same(str(a['C838_forecasts_sha256']),desc['sha256']);assert int(a['C838_head_index'])==2
            for j,name in enumerate(a['names']):people.append(dict(branch=tag,block=block,h=h,ticker=str(name),active=int(a['active'][j]),rows=int(a['counts'][j]),private_ready=int(a['private_ready'][:,j].sum()),common_only=int(a['common_only'][:,j].sum()),rank_pass=int(extra['rank_pass'])))
            blocks.append(dict(branch=tag,block=block,h=h,m=int(a['m']),D=int(a['D']),rank=int(extra['rank']),required_rank=int(extra['required_rank']),reference=float(extra['reference']),tolerance=float(extra['tolerance']),nuisance_rank=int(extra['nuisance_rank']),augmented_rank=int(extra['augmented_rank']),potential=int(extra['potential'])))
            for name in a.files:
                value=a[name];description=manifest['arrays'][path.stem][name];assert list(value.shape)==description['shape'] and str(value.dtype)==description['dtype'] and sha256(value.tobytes()).hexdigest()==description['sha256']
            artifacts.append(dict(file=filename,sha256=sha256(path.read_bytes()).hexdigest()))
        print('PASS independent rank-only',filename,flush=True)
    gates=[];table=pd.DataFrame(blocks)
    for (tag,h),group in table.groupby(['branch','h']):
        quarter=group.block.str.contains('Q');wins=int(group.loc[quarter,'potential'].sum());n=int(quarter.sum());outer=int(group.loc[~quarter,'potential'].item());gates.append(dict(branch=tag,h=int(h),quarters=wins,total_quarters=n,outer=outer,potential=int(wins*4>=n*3 and outer)))
    passed=all(row['potential'] for row in gates);verdict=json.loads((folder/'verdict.json').read_text());assert verdict['global_potential_passed']==passed and verdict['technical_failure'] is False
    assert verdict['next_phase']==('WAIT_INDEPENDENT_AND_SEPARATE_FIT_FREEZE' if passed else 'STOP_BEFORE_ALL_NEW_FITS_AND_QUALITY')
    for name in ('response_arrays_read','coefficients_read','fit','currentY'):assert verdict[name] is False
    for name,rows,keys in [('precontrol_personal',people,['branch','block','h','ticker']),('precontrol_blocks',blocks,['branch','block','h']),('precontrol_gate',gates,['branch','h'])]:
        own=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True);ref=pd.read_csv(folder/(name+'.csv'),dtype={'block':str}).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(own[ref.columns],ref,check_dtype=False,atol=1.e-11,rtol=1.e-11);own.to_csv(OUT/(name+'.csv'),index=False)
    report=dict(passed=True,files=54,personal=918,global_potential_passed=passed,potential_gates=gates,independent_rank_designs=len(cache),arrays_passed=True,D_passed=True,source_join=True,raw_past_pathreason=True,raw_hclock=True,masks_passed=True,centers_passed=True,rank_spectra_passed=True,C_descriptor_only=True,
       response_arrays_read=False,coefficients_read=False,fit=False,currentY=False,C_forecasts_decoded=False,artifacts=artifacts)
    (OUT/'input_validation.json').write_text(json.dumps(report,indent=2)+'\n');print('PASS independent839 metadata54/918; global potential',passed)

if __name__=='__main__':
    if '--inputs-root-authorized' not in sys.argv:raise SystemExit('STOP: metadata-only root authorization required before readers')
    main()
