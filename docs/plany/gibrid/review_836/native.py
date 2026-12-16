"""Independent K839 own-cut H -> native transforms -> optimum -> forecasts."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from inputs import source,morning
from ordinary import objective,solve

BASE=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
FINAL=('N','A','V','M','Q','K')
A=[0,1,2,3,4,5,9,10,11,12]
COLS=(list(range(5)),A,A+[6],A+[7],A+[13],A+[8])
ACTIVE=np.array([[p in cols for p in range(14)] for cols in COLS])


def load(path):
    with np.load(path) as a:return {k:a[k] for k in a.files}


def close(actual,expected,name):
    actual=np.asarray(actual);expected=np.asarray(expected)
    assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
    if expected.dtype.kind=='f':
        np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected),err_msg=name)
        use=np.isfinite(expected);error=abs(actual[use]-expected[use]);limit=1e-9*np.maximum(1,abs(expected[use]))
        assert np.all(error<=limit),(name,float(np.max(error/limit)))
    else:np.testing.assert_array_equal(actual,expected,err_msg=name)


def raw(H,parent,c,q):
    def ratio(a,b):return np.log1p((a-b)/b)
    return np.column_stack([ratio(H[0],parent),ratio(H[1],H[0]),ratio(H[2],H[1]),ratio(H[3],H[1]),ratio(H[4],H[1]),c,q])


def main():
    assert json.loads((OUT/'nuisance_validation.json').read_text())['passed']
    paths=sorted(p for p in (BASE/'early_836').glob('*.npz') if not p.name.startswith(('bank_','query_','nuisance_')))
    assert len(paths)==54
    frames={tag:source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    snapshot={};history={tag:{} for tag in frames};parent_map={}
    for path in sorted((OUT/'nuisance').glob('*.npz')):
        suffix=path.stem[len('nuisance_'):];tag,block=suffix.split('_');nu=load(path)
        query=morning(frames[tag],sorted(frames[tag].ticker.unique()),nu['s'])
        snapshot[tag,block]=(nu,query)
        for d,s in enumerate(nu['s']):
            assert str(s) not in history[tag]
            history[tag][str(s)]=dict(H=nu['H'][:,d],known=nu['stats'][d,:,12].astype(bool),c=query['c'][d],q=query['q'][d],capture=query['source_capture_utc'][d],cut=nu['bank_cut'],bank_hash=nu['bank_hash'])
    for tag in frames:
        for h in (1,5,22):
            for path in (BASE/'early_828').glob(f'evaluate_{tag}_*_{h}.npz'):
                with np.load(path) as a:
                    for s,f in zip(a['s'],a['L_J']):parent_map[tag,h,str(s)]=f.copy()
    people=[];reports=[];forecast_values=0;fitted_count=0;max_forecast_error=0.
    for path in paths:
        tag,block,h=path.stem.split('_');h=int(h);hz=(1,5,22).index(h)
        actual=load(path);oldpath=BASE/f'early_835/{path.name}';old=load(oldpath)
        assert str(actual['source_835_sha256'])==sha256(oldpath.read_bytes()).hexdigest()
        nu,query=snapshot[tag,block];H=nu['H'];known=nu['stats'][:,:,12].astype(bool)
        origins,persons=old['train_s'],old['train_i'];past=[history[tag][str(s)] for s in origins]
        historical_known=np.array([p['known'][j] for p,j in zip(past,persons)],bool)
        select=old['train_pathvalid']&historical_known;ii=persons[select]
        historical_H=np.array([p['H'][:,j,hz] for p,j,take in zip(past,persons,select) if take]).T if select.any() else np.empty((5,0))
        c=np.array([p['c'] for p,take in zip(past,select) if take]).reshape(-1,4)
        q=np.array([p['q'] for p,take in zip(past,select) if take])
        selected_origin=origins[select];selected_v=old['train_v'][select]
        parent=np.array([parent_map[tag,h,str(s)][j] for s,j in zip(selected_origin,ii)])
        truth=[]
        for target,j in zip(selected_v[:,hz],ii):
            rows=frames[tag][(frames[tag].ticker==old['names'][j])&(frames[tag].date==pd.Timestamp(target))]
            assert len(rows)==1;truth.append(float(rows.rv.iloc[0]))
        truth=np.array(truth);rho=truth/parent
        close(actual['original_s'],origins,'original_s');close(actual['original_i'],persons,'original_i')
        close(actual['original_v'],old['train_v'],'original_v');close(actual['original_Hknown'],historical_known,'historical_known')
        close(actual['train_original_mask'],select,'training_mask');close(actual['train_s'],selected_origin,'train_s')
        close(actual['train_v'],selected_v,'train_v');close(actual['train_i'],ii,'train_i')
        close(actual['train_parent_LJ'],parent,'train_parent');close(actual['train_Y'],truth,'Y_h');close(actual['train_rho'],rho,'rho_h')
        close(actual['historical_H'],historical_H,'historical_H');close(actual['historical_c'],c,'historical_c');close(actual['historical_q'],q,'historical_q')
        cuts=np.array([p['cut'] for p,take in zip(past,select) if take],dtype='datetime64[D]')
        hashes=np.array([str(p['bank_hash']) for p,take in zip(past,select) if take],dtype='U64')
        close(actual['historical_bank_cut'],cuts,'historical_cut');close(actual['historical_bank_hash'],hashes,'historical_hash')
        assert (cuts<=selected_origin).all()
        raw_train=raw(historical_H,parent,c,q)
        query_parent=np.array([parent_map[tag,h,str(s)] for s in query['s']])
        np.testing.assert_array_equal(query_parent,old['query_LJ'])
        close(actual['query_parent_LJ'],query_parent,'query_parent_h');close(actual['query_Hknown'],known,'query_known')
        raw_query=np.full((len(query['s']),17,10),np.nan)
        for j in range(17):
            take=known[:,j]
            raw_query[take,j]=raw(H[:,take,j,hz],query_parent[take,j],query['c'][take],query['q'][take])
        close(actual['raw_train'],raw_train,'raw_train');close(actual['raw_query'],raw_query,'raw_query')
        X=np.zeros((len(ii),14));X[:,0]=1;X[:,1:4]=old['train_z'][select]
        QX=np.zeros((len(query['s']),17,14));QX[:,:,0]=1;QX[:,:,1:4]=old['query_z']
        center=np.zeros((17,10));ranges=center.copy();scales=center.copy();eligible=np.zeros(17,bool);span=np.zeros((17,2));common=np.zeros_like(known)
        beta=np.zeros((6,17,14));fitted=np.zeros((6,17),bool)
        forecast=np.broadcast_to(query_parent,(6,*query_parent.shape)).copy()
        for j,name in enumerate(query['names']):
            take=ii==j;tx=raw_train[take];now=known[:,j]
            if len(tx):center[j]=np.mean(tx,axis=0);ranges[j]=np.max(abs(tx-center[j]),axis=0)
            scales[j]=np.where(ranges[j]>1e-10,ranges[j],0.)
            z=np.zeros_like(tx);np.divide(tx-center[j],scales[j],out=z,where=scales[j]>0);X[take,4:]=np.clip(z,-1,1)
            z=np.zeros_like(raw_query[now,j]);np.divide(raw_query[now,j]-center[j],scales[j],out=z,where=scales[j]>0);QX[now,j,4:]=np.clip(z,-1,1)
            residual=0.;rank=0
            if take.sum()>=22:
                coef,_,rank,_=np.linalg.lstsq(X[take][:,A],X[take,6],rcond=1e-12)
                residual=float(np.max(abs(X[take,6]-np.einsum('ij,j->i',X[take][:,A],coef)),initial=0))
            span[j]=residual,rank;eligible[j]=take.sum()>=22 and residual>1e-10
            common[:,j]=known[:,j]&old['query_valid'][:,j]&eligible[j]
            if eligible[j]:
                for k,cols in enumerate(COLS):
                    px=np.ascontiguousarray(actual['train_X'][take][:,cols]);pr=actual['train_rho'][take]
                    p_beta=actual['beta'][k,j,cols]
                    value,g,Hessian=objective(p_beta,px,pr)
                    assert np.max(abs(g))<=1e-11,(path.name,name,FINAL[k],'primary_certificate',np.max(abs(g)))
                    assert np.linalg.eigvalsh(Hessian).min()>=22-1e-9
                    cert=actual['certificates'][k,j]
                    np.testing.assert_allclose([value+pr.sum(),value,np.max(abs(g))],cert[:3],atol=1e-9,rtol=1e-9)
                    answer,_,_=solve(np.ascontiguousarray(X[take][:,cols]),rho[take])
                    beta[k,j,cols]=answer;fitted[k,j]=True
                    shift=np.einsum('ij,j->i',QX[:,j,cols],answer)
                    forecast[k,common[:,j],j]=query_parent[common[:,j],j]*np.exp(np.clip(shift[common[:,j]],-.5,.5))
            differences={}
            for k,label in [(1,'VA'),(3,'VM'),(4,'VQ'),(5,'VK')]:differences[label]=int(np.sum(abs(np.log(forecast[2,:,j]/forecast[k,:,j]))>1e-12))
            captures=np.array([p['capture'] for p,take0 in zip(past,select) if take0])[take]
            active=bool(eligible[j] and common[:,j].sum()>=22 and min(differences.values())>=22)
            people.append(dict(branch=tag,block=block,h=h,ticker=str(name),original_rows=int(np.sum(persons==j)),rows=int(take.sum()),source_eligible=int(eligible[j]),span_residual=residual,rank_A=int(rank),supported=int(common[:,j].sum()),native_captures=len(np.unique(captures)),raw_V_range=float(np.ptp(raw_train[take,2])) if take.any() else 0.,divisor_V=float(scales[j,2]),divisor_M=float(scales[j,3]),**differences,active=int(active)))
        for field,value in [('normalizer_center',center),('normalizer_range',ranges),('normalizer_scale',scales),('train_X',X),('query_X',QX),('source_eligible',eligible),('source_span',span),('query_common_known',common),('fitted',fitted),('active_columns',ACTIVE)]:close(actual[field],value,field)
        for k,cols in enumerate(ACTIVE):assert (actual['beta'][k,:,~cols]==0).all()
        assert (actual['beta'][~fitted]==0).all() and np.isnan(actual['certificates'][~fitted]).all()
        diff=abs(forecast-actual['forecasts']);relative=diff/actual['forecasts']
        assert np.max(diff)<=1e-11 and np.max(relative)<=1e-11,(path.name,'forecast',np.max(relative))
        max_forecast_error=max(max_forecast_error,float(np.max(relative)));forecast_values+=forecast.size;fitted_count+=int(fitted.sum())
        reports.append(dict(file=path.name,fitted=int(fitted.sum()),max_relative_forecast_error=float(np.max(relative))))
        print(path.name,flush=True)
    own=pd.DataFrame(people);reference=pd.read_csv(BASE/'early_836/personal.csv')
    keys=['branch','block','h','ticker'];own=own.sort_values(keys).reset_index(drop=True);reference=reference.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(own[reference.columns],reference,atol=1e-9,rtol=1e-9,check_dtype=False)
    support=own.groupby(['branch','block','h']).active.sum().reset_index(name='active_names');support['active']=(support.active_names>=9).astype(int)
    gates=[]
    for (tag,h),a in support.groupby(['branch','h']):
        q=a.block.str.contains('Q');wins=int(a.loc[q,'active'].sum());outer=int(a.loc[~q,'active'].item())
        gates.append(dict(branch=tag,h=int(h),quarters=wins,total_quarters=int(q.sum()),outer=outer,passed=int(wins*4>=q.sum()*3 and outer)))
    own_gate=pd.DataFrame(gates);ref=pd.read_csv(BASE/'early_836/gate.csv');pd.testing.assert_frame_equal(own_gate[ref.columns],ref,check_dtype=False)
    own.to_csv(OUT/'personal.csv',index=False);own_gate.to_csv(OUT/'gate.csv',index=False)
    result=dict(files=reports,forecast_values=forecast_values,fitted=fitted_count,max_relative_error=max_forecast_error,gates=gates,passed=True,end_to_end_from_own_H=True)
    (OUT/'native_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
