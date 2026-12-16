"""Independent metadata-only 838 precontrol. No response/coefficient/quality array reads."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[4];BASE=REPO/'docs/plany/gibrid';OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO));sys.path.insert(0,str(BASE/'review_837'))
from source_inputs import Source

def same(x,y):
    if np.asarray(x).dtype.kind in 'fc':np.testing.assert_allclose(x,y,atol=1.e-11,rtol=1.e-11,equal_nan=True)
    else:np.testing.assert_array_equal(x,y)

def physical(frame,names,origins):
    reason=np.zeros((len(origins),17),np.int8)
    target=np.full((len(origins),17,3),np.datetime64('NaT'),dtype='datetime64[D]')
    for j,name in enumerate(names):
        a=frame.loc[frame.ticker==name].sort_values('date');d=a.date.to_numpy(dtype='datetime64[D]');past_rv=a.rv.to_numpy()
        for k,pos in enumerate(np.searchsorted(d,origins)):
            if pos<22:reason[k,j]=1
            else:
                previous=past_rv[pos-22:pos];dates=d[pos-22:pos]
                if not np.isfinite(previous).all():reason[k,j]=2
                elif (previous<=0).any():reason[k,j]=3
                elif name=='IRAO' and np.any(dates==np.datetime64('2015-01-20')):reason[k,j]=4
            if pos<len(d) and d[pos]==origins[k]:
                for hi,h in enumerate((1,5,22)):
                    if pos+h<len(d):target[k,j,hi]=d[pos+h] # calendar only; NEVER access target RV.
    return reason,target

def metadata(idx,s,z,c,q,vintage,common,qz,qc,qq,known,reason,parent,legacy):
    counts=np.bincount(idx[common],minlength=17)
    versions=np.array([len(np.unique(vintage[common&(idx==j)])) for j in range(17)])
    levels=np.array([len(np.unique(q[common&(idx==j)],axis=0)) for j in range(17)])
    active=(counts>=22)&(versions>=4)&(levels>=3);selected=common&active[idx]
    D=len(np.unique(s[selected]));weight=np.zeros(len(idx))
    for j in np.flatnonzero(active):weight[selected&(idx==j)]=D/(17*counts[j])
    cr=known[:,None]&(reason==0)&np.isfinite(parent)&(parent>0);pr=cr&active[None,:]&legacy&np.isfinite(qz).all(2)
    ready=(pr|(cr&~active[None,:]))&(active.sum()>=9);rankc=rankcq=0;res=np.nan
    if selected.any():
        b=np.column_stack([np.ones(selected.sum()),c[selected]]);w=np.sqrt(weight[selected])[:,None]
        coef=np.linalg.lstsq(b*w,q[selected]*w,rcond=1.e-12)[0]
        residual=q[selected]-np.sum(b[:,:,None]*coef[None,:,:],axis=1)
        rankc=int(np.linalg.matrix_rank(b*w,tol=1.e-12));rankcq=int(np.linalg.matrix_rank(np.column_stack([b,q[selected]])*w,tol=1.e-12));res=float(abs(residual).max())
    return dict(active=active,counts=counts,vintage_counts=versions,q_counts=levels,selected=selected,weights=weight,D=np.array(D),m=np.array(active.sum()),
       common_ready=cr,private_ready=pr,eligible=ready,common_only=ready&~active[None,:],fallback=~ready,private_cold=~active,
       rank_c=np.array(rankc),rank_cq=np.array(rankcq),q_residual_max=np.array(res))

def main():
    from models_v2.gl3v.gibrid.input838 import guard
    guard(caller=REPO/'models_v2/gl3v/gibrid/screen838.py') # BEFORE any source/NPZ/panel reader.
    expected=[]
    for tag,year in [('full',2016),('T2019',2018)]:
        blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        expected.extend(f'{tag}_{b}_{h}.npz' for b in blocks for h in (1,5,22))
    folder=BASE/'early_838_inputs';assert {p.name for p in folder.glob('*.npz')}==set(expected)
    manifest=json.loads((folder/'manifest.json').read_text());source=Source();q0,_=source.q0()
    native_manifest=json.loads((BASE/'early_835/manifest.json').read_text())
    from models_v2.gl3v.gibrid.screen591 import source as raw_source
    frames={tag:raw_source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    people=[];blocks=[];artifacts=[]
    copied=('names','train_s','train_v','train_i','train_z','train_pathvalid','query_s','query_z','query_LJ','query_valid','target_anchor')
    for filename in sorted(expected):
        path=folder/filename;tag,block,htext=path.stem.split('_');h=int(htext)
        with np.load(path) as a,np.load(BASE/'early_835'/filename) as old:
            assert not ({'train_r','Y','train_Y','rho','beta','forecasts','loss'}&set(a.files))
            assert int(a['h'])==h and str(a['target_anchor'])==f'L_J_h{h}'
            period=pd.Period(block,freq='Q' if 'Q' in block else 'Y')
            same(a['cut'],np.array(period.start_time,dtype='datetime64[D]'))
            assert ((a['query_s']>=np.datetime64(period.start_time,'D'))&(a['query_s']<=np.datetime64(period.end_time,'D'))).all()
            for key in copied:
                value=old[key];desc=native_manifest[path.stem][key]
                assert list(value.shape)==desc['shape'] and str(value.dtype)==desc['dtype'] and sha256(value.tobytes()).hexdigest()==desc['sha256']
                same(value,a[key])
            train=source.fields(a['train_s']);query=source.fields(a['query_s'])
            for prefix,data in [('train',train),('query',query)]:
                for key,value in data.items():same(value,a[prefix+'_'+key])
            same(q0,a['q0']);idx=a['train_i'];s=a['train_s'];v=a['train_v']
            unique,inverse=np.unique(s,return_inverse=True);past,dates=physical(frames[tag],a['names'],unique)
            same(past[inverse,idx]==0,a['train_pathvalid']);same(dates[inverse,idx],v)
            assert ((s<v[:,0])&(v[:,0]<v[:,1])&(v[:,1]<v[:,2])&(v[:,2]<a['cut'])).all()
            reason,_=physical(frames[tag],a['names'],a['query_s']);same(reason,a['query_pathreason']);same(reason,old['query_pathreason'])
            common=(past[inverse,idx]==0)&train['source_known'];same(common,a['train_common'])
            control=metadata(idx,s,a['train_z'],train['c'],train['q'],train['source_vintage'],common,a['query_z'],query['c'],query['q'],query['source_known'],reason,a['query_LJ'],a['query_valid'])
            for key,value in control.items():same(value,a[key])
            potential=0
            for j,name in enumerate(a['names']):
                take=common&(idx==j);count=int(control['private_ready'][:,j].sum());ok=int(control['active'][j] and count>=22 and control['m']>=9);potential+=ok
                ranges={}
                for label in ('q','c'):
                    values=train[label][take]
                    for col in range(values.shape[1]):
                        ranges[f'{label}{col}_min']=float(min(values[:,col])) if len(values) else np.nan
                        ranges[f'{label}{col}_max']=float(max(values[:,col])) if len(values) else np.nan
                people.append(dict(branch=tag,block=block,h=h,ticker=str(name),rows=int(control['counts'][j]),vintages=int(control['vintage_counts'][j]),q_states=int(control['q_counts'][j]),
                  private_active=int(control['active'][j]),private_ready=count,common_ready=int(control['common_ready'][:,j].sum()),common_only=int(control['common_only'][:,j].sum()),potential=ok,**ranges))
            blocks.append(dict(branch=tag,block=block,h=h,m=int(control['m']),D=int(control['D']),weight_sum=float(control['weights'].sum()),potential_names=potential,potential=int(potential>=9)))
            for key in a.files:
                value=a[key];desc=manifest['arrays'][path.stem][key]
                assert list(value.shape)==desc['shape'] and str(value.dtype)==desc['dtype'] and sha256(value.tobytes()).hexdigest()==desc['sha256']
            artifacts.append(dict(file=filename,sha256=sha256(path.read_bytes()).hexdigest()))
        print('PASS metadata-only',filename,flush=True)
    table=pd.DataFrame(blocks);gates=[]
    for (tag,h),group in table.groupby(['branch','h']):
        quarterly=group.block.str.contains('Q');wins=int(group.loc[quarterly,'potential'].sum());n=int(quarterly.sum());outer=int(group.loc[~quarterly,'potential'].item())
        gates.append(dict(branch=tag,h=int(h),quarters=wins,total_quarters=n,outer=outer,potential=int(wins*4>=n*3 and outer)))
    for name,rows,keys in [('precontrol_personal',people,['branch','block','h','ticker']),('precontrol_blocks',blocks,['branch','block','h']),('precontrol_gate',gates,['branch','h'])]:
        own=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True);ref=pd.read_csv(folder/(name+'.csv'),dtype={'block':str}).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(own[ref.columns],ref,check_dtype=False,atol=1.e-11,rtol=1.e-11)
        own.to_csv(OUT/(name+'.csv'),index=False)
    result=dict(passed=True,files=54,personal=len(people),potential_gates=gates,source_join=True,raw_past_pathreason=True,raw_hclock=True,
       arrays_passed=True,masks_passed=True,D_passed=True,response_arrays_read=False,fit=False,currentY=False,coefficients_read=False,artifacts=artifacts,checker_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'input_validation.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS independent838 metadata-only54/918; no r/Y/beta/fit')

if __name__=='__main__':
    if '--inputs-root-authorized' not in sys.argv:raise SystemExit('STOP: metadata-only root authorization required before readers')
    main()
