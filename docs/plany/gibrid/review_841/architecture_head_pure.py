"""No historical IO: independent HEAD841 complete path on invented parameters."""
from types import SimpleNamespace
import ast,json
import numpy as np
from . import architecture_head_math as own
from .architecture_head_guard import authorize
from .architecture_primary_pure import fixture
from models_v2.gl3v.gibrid import options_head841 as primary,options_predict841 as predicting


def main():
    try:authorize(SimpleNamespace(head_root_authorized=False))
    except ValueError as error:assert str(error)=='INDEPENDENT841_HEAD_NOT_GRANTED'
    else:raise AssertionError('Default HEAD reader open')
    spec,response,D,count=fixture(9,1.)
    n=len(spec['XA']);arrays=dict(spec,counts=np.r_[np.full(9,D),np.zeros(8,int)],train_i=np.tile(np.arange(9),D),
        take=np.arange(n),geometry_D=D,geometry_M=spec['geometry']['M'],geometry_weight_num=spec['geometry']['weight_num'],geometry_weight_den=spec['geometry']['weight_den'])
    betas={};parameters={}
    for rule in ('A','L','S'):
        fitted=primary.fit_rule(spec,response,rule);parameters[rule]=fitted
        for key,value in fitted.items():
            arrays[rule+'_'+('certificate_json' if key=='certificate' else key)]=np.array(json.dumps(value,default=lambda v:v.tolist(),sort_keys=True)) if key=='certificate' else value
        problem=own.problem(arrays,rule,response['Y'],response['LJ']);betas[rule],gradient=own.parameters(arrays,rule,problem)
        assert gradient<=1e-11
    rng=np.random.default_rng(99841);days=4;c=rng.normal(size=(days,4))*.2;p=rng.normal(size=(days,3))*.2
    q=np.column_stack([p]+[c[:,j,None]*p for j in range(4)]);z=rng.normal(size=(days,17,3))*.2;z[:,9:]=np.nan
    common=np.ones((days,17),bool);joint=common.copy();joint[0,0]=False;common[1]=False
    c[1]=np.nan;q[1]=np.nan;u=np.array([.2,np.nan,-.4,.8]);anchor=np.full((days,17),.0004)
    for prefix in ('query','civil'):
        for k,v in dict(LJ=anchor,z=z,C=c,level=q,u=u,common_ready=common,joint_ready=joint).items():arrays[prefix+'_'+k]=v
    for policy in ('FULL','A_ONLY','COLD_LJ'):
        arrays['policy']=policy;observed=own.issuance(arrays,betas)
        fitted=dict(policy=policy,active=spec['active'],parameters=parameters)
        expected=predicting.predict(fitted,anchor,z,c,q,u,common,joint)
        for prefix in ('query','civil'):
            for k,v in expected.items():np.testing.assert_allclose(observed[prefix][k],v,rtol=1e-11,atol=1e-11)
        counts,passed=own.support(arrays,observed['query']);assert counts.shape==(17,3) and passed is False
    from pathlib import Path
    tree=ast.parse(Path(__file__).with_name('architecture_head_verify.py').read_text())
    run=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run')
    assert 'authorize(args)' in ast.unparse(run.body[0])
    import symtable
    symbols=next(x for x in symtable.symtable(Path(__file__).with_name('architecture_head_verify.py').read_text(),'verify','exec').get_children() if x.get_name()=='run')
    assert symbols.lookup('fields').is_global()
    assert not any(isinstance(x,ast.Name) and x.id in ('prepare','train','labels') for x in ast.walk(run))
    print('PASS HEAD841 defaultguard / canonicalA-L-S / cold+A_ONLY+full / nativecivil / support; historical0')


if __name__=='__main__':main()
