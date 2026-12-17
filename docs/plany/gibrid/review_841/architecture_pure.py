"""Independent841 native geometry/dense solver fixtures; no data/API readers."""
from decimal import Decimal,localcontext
from pathlib import Path
import json,sys
import numpy as np
import mpmath as mp
from . import architecture_geometry as geometry,architecture_solver as solver
from .reserve_objective import original

DOC=Path(__file__).resolve().parent


def main():
    with localcontext() as context:
        context.prec=5
        assert geometry.ratio_identity(Decimal('2'),Decimal('3'))!=geometry.ratio_identity(Decimal('2'),Decimal('3.0000000000000000000000000001'))
        assert geometry.ratio_identity(Decimal('2'),Decimal('3'))==geometry.ratio_identity(Decimal('4'),Decimal('6'))
    index=np.repeat(np.arange(9),24);origin=np.tile(np.arange(24),9)+index
    obs=np.datetime64('2015-01-01')+origin.astype('timedelta64[D]')
    v1=[Decimal(10+int(t)) for t in origin];v2=[Decimal(11+int(t)) for t in origin]
    eligible=geometry.eligibility(index,obs,v1,v2);np.testing.assert_array_equal(eligible['active'],np.arange(9))
    take,w,D,common=geometry.measure(index,origin,eligible['active'])
    exactw=geometry.exact_common_weights(index,origin,eligible['active'])
    assert all(abs(float(v)-common[k])<1e-14 for k,v in exactw.items())
    assert D==32 and D>24 and abs(sum(common.values())-D*9/17)<1e-12
    z=np.column_stack((np.sin(origin),np.cos(origin),np.sin(origin/3)))
    private=geometry.private_design(index,z,eligible['active']);assert private.shape==(216,27)
    qz=np.full((17,3),np.nan);qz[:9]=1.
    legacy=np.zeros(17,bool);legacy[:9]=True;legacy[0]=False
    ready=geometry.query_mask(np.arange(9),np.arange(17),qz,legacy,np.ones(17,bool))
    assert not ready[0] and ready[1:].all()
    axis=np.array(['2015-01-02','2015-01-05','2015-01-06','2015-01-08'],dtype='datetime64[D]')
    origins=np.array(['2015-01-02','2015-01-03'],dtype='datetime64[D]')
    civil=geometry.point_targets([axis]*17,origins,1,np.datetime64('2015-01-31'))
    native=geometry.point_targets([axis]*17,origins,1,np.datetime64('2015-01-31'),True)
    assert (civil==np.datetime64('2015-01-05')).all() and np.isnat(native[1]).all()
    cases=[]
    for p,scale in ((32,0.),(47,1.),(48,1.),(56,0.),(71,1.),(72,1.),(72,1e4)):
        row=np.arange(170)[:,None];col=np.arange(p)[None,:]
        X=np.sin(row*.11+col*.31)+.2*np.cos(row*.13-col*.29)
        X[np.abs(X)<.1]=0
        B=np.sin(np.arange(15)[:,None]*.17+np.arange(15)[None,:]*.23)
        private=27 if p<50 else 51
        P=np.eye(p)*22.;P[:private,:private]=np.eye(private)*(22/17)
        if scale:P[private+5:private+20,private+5:private+20]+=scale*np.einsum('ki,kj->ij',B,B,optimize=False)
        rho=np.exp(.1*X[:,0]+.03*X[:,-1]);weights=np.linspace(.1,.3,len(X))
        beta=np.array(solver.solve(X,rho,weights,P),dtype=object)
        exact=solver.ExactOriginal(X,rho,weights,P)
        value,g,penalty=exact.evaluate(beta)
        with mp.workdps(55):assert max(abs(x) for x in g)<mp.mpf('1e-20')
        arbitrary=np.linspace(-.01,.01,p)
        own_value,own_g,own_penalty=exact.evaluate(arbitrary)
        # Decimal40 implementation is a second, non-imported objective oracle.
        check=original(X,rho,weights,P,[Decimal.from_float(float(v)) for v in arbitrary])
        # Reserve original is delta or raw according to its declared fields;
        # compare direct gradients, independent of the rho additive constant.
        with mp.workdps(55):
            raw_value=own_value+mp.fsum(mp.mpf(float(a))*mp.mpf(float(b)) for a,b in zip(weights,rho))
            assert abs(float(raw_value)-float(check['objective']))<1e-10
            assert abs(float(own_penalty)-float(check['penalty']))<1e-10
        expected=np.array([float(v) for v in check['gradient']])
        np.testing.assert_allclose(np.array(own_g,float),expected,atol=1e-10,rtol=1e-12)
        cases.append(dict(free=p,roughness_scale=scale,true_gradient=float(max(abs(x) for x in g))))
    result=dict(passed=True,scope='PURE_INDEPENDENT_841_NATIVE_DENSE_FRAMEWORK',source_reads=0,
        actual_inputs=0,actual_fit=0,quality=0,exact_fraction_updates=True,unionD_fixed17=True,
        native3KGE=True,inactive_common_mask=True,sameorigin_point_targets=True,original_dense_minima=cases)
    path=DOC/'architecture_preparation.json'
    if '--check' in sys.argv:
        old=json.loads(path.read_text());assert len(old['original_dense_minima'])==len(cases)
        for c in cases:assert c['true_gradient']<1e-20
    else:
        with path.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent841 exactupdates/native3KGE/pointtargets/dense56,71,72/maxroughness; historical0')


if __name__=='__main__':main()
