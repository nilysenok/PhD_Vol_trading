"""Independent839 input/rank helper checks; artificial features only, no response/fit."""
from pathlib import Path
from unittest.mock import patch
import sys,ast,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import screen839 as main
from models_v2.gl3v.gibrid.screen838 import metadata as previous
rng=np.random.default_rng(108395);records=[]
for m in (8,9,17):
    counts=np.array([26+j for j in range(m)]+[([0,6,21][j%3]) for j in range(17-m)])
    idx=np.repeat(np.arange(17),counts);s=np.concatenate([np.arange(n)+j for j,n in enumerate(counts)])
    z=rng.uniform(-1,1,(len(idx),3));c=np.column_stack([s/100,(1+np.sin(s/4))/2,(1+np.cos(s/7))/2]);q=np.column_stack([np.tanh(np.sin(s/8)),np.tanh(np.cos(s/11))])
    zq=rng.uniform(-1,1,(30,17,3));zq[:,m:]=np.nan;valid=np.ones((30,17),bool);common=np.ones(len(idx),bool)
    old=previous(idx,s,z,c,q,s//5,common,zq,np.zeros((30,3)),np.zeros((30,2)),np.ones(30,bool),np.zeros((30,17),int),np.ones((30,17)),valid)
    arrays=dict(train_i=idx,train_s=s,train_z=z,train_c=c,train_q=q,**old);result=main.metadata(arrays)
    if m<9:
        assert result['global_cold'] and not result['potential'] and not result['helmert'].any();assert np.isnan(result['mu']).all();continue
    selected=np.flatnonzero(common&(idx<m));D=len(np.unique(s[selected]));weight=np.array([D/(17*counts[j]) for j in idx[selected]])
    mu=np.full((17,2),np.nan);nu=np.full((17,3),np.nan)
    for j in range(m):mu[j]=q[idx==j].mean(0);nu[j]=c[idx==j].mean(0)
    row=np.arange(m)[:,None];col=np.arange(1,m)[None,:];H=np.where(row<col,1.,np.where(row==col,-col,0.))/np.sqrt(col*(col+1))
    a=3*m;k=a+m-1;d=k+3*(m-1);shared=d+2*(m-1);X=np.zeros((len(selected),shared+6))
    for t,p in enumerate(selected):
        j=idx[p];X[t,3*j:3*j+3]=z[p];X[t,a:k]=H[j];X[t,k:d]=np.outer(H[j],c[p]-nu[j]).ravel();X[t,d:shared]=np.outer(H[j],(q[p]-mu[j])/2).ravel()
    X[:,shared:]=np.column_stack([np.ones(len(selected)),c[selected],q[selected]])
    I=X[:,np.r_[np.arange(d),np.arange(shared,shared+6)]]*np.sqrt(weight)[:,None];A=X[:,d:shared]*np.sqrt(weight)[:,None]
    aug=np.linalg.svd(np.c_[I,A],compute_uv=False);tau=aug[0]*1.e-12;u,sing,vt=np.linalg.svd(I,full_matrices=False);keep=sing>tau
    coef=np.einsum('ir,rj->ij',vt[keep].T/sing[keep],np.einsum('nr,np->rp',u[:,keep],A,optimize=False),optimize=False)
    residual=np.linalg.svd(A-np.einsum('ni,ip->np',I,coef,optimize=False),compute_uv=False)
    expected=dict(rank=int((residual>tau).sum()),required_rank=2*(m-1),nuisance_rank=int(keep.sum()),augmented_rank=int((aug>tau).sum()))
    for key,value in expected.items():assert result[key]==value
    assert result['rank_pass'] and result['potential'];np.testing.assert_array_equal(result['mu'],mu);np.testing.assert_array_equal(result['nu'],nu);np.testing.assert_array_equal(result['helmert'],H)
    np.testing.assert_allclose(result['reference'],aug[0],rtol=1.e-14);np.testing.assert_allclose(result['tolerance'],tau,rtol=1.e-14)
    for key,value in [('nuisance_singular_values',sing),('augmented_singular_values',aug),('residual_singular_values',residual)]:np.testing.assert_allclose(result[key],value,atol=1.e-11,rtol=1.e-11)
    bad=main.metadata(dict(arrays,train_q=2*c[:,:2]-1));assert bad['rank']==0 and not bad['potential']
    records.append(dict(active=m,rank=expected['rank'],D=D,dimension_I=7*m+2,dimension_S=9*m))
class GateStop(Exception):pass
def stop(*args,**kwargs):raise GateStop
with patch.object(main,'guard',stop),patch.object(main.np,'load',side_effect=AssertionError('NPZ before gate')):
    try:main.preflight()
    except GateStop:pass
    else:raise AssertionError('first caller/source gate missing')
with patch.object(main,'preflight',stop),patch.object(main.np,'load',side_effect=AssertionError('NPZ before preflight')):
    try:main.run()
    except GateStop:pass
    else:raise AssertionError('reader before preflight')
for key in main.ALLOWED:assert key not in ('train_r','historical_r','rho','Y','beta_private','beta_shared','beta_decimal','forecasts')
tree=ast.parse(Path(main.__file__).read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
for call in (n for n in ast.walk(run) if isinstance(n,ast.Call)):
    name=call.func.id if isinstance(call.func,ast.Name) else call.func.attr if isinstance(call.func,ast.Attribute) else ''
    assert name not in ('solve','predict','decode')
    if name=='encode':
        assert isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Call)
        serialization=call.func.value.func
        assert isinstance(serialization,ast.Attribute) and serialization.attr in ('to_csv','dumps')
loads=[n for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='load'];assert len(loads)==1
assert isinstance(loads[0].args[0],ast.Name) and loads[0].args[0].id=='path' # C payload never opened.
blocks=[]
for tag,year in [('full',2016),('T2019',2018)]:
    periods=[f'{y}Q{j}' for y in range(2015,year) for j in (1,2,3,4)]+[str(year)]
    for h in (1,5,22):blocks.extend(dict(branch=tag,block=b,h=h,potential=int(b!='2015Q1')) for b in periods)
assert all(row['potential'] for row in main.potential_gates(blocks))
blocks[1]['potential']=0
assert not all(row['potential'] for row in main.potential_gates(blocks))
report=dict(passed=True,synthetic_only=True,response_or_coefficient_payload_read=False,fit=False,cold8=True,asynchronous_rank=records,guard_before_reader=True,C_descriptor_only=True)
(Path(__file__).parent/'metadata_code_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
