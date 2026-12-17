"""Independent numerical references against artificial primary fixtures only."""
from pathlib import Path
import json,sys
import numpy as np
import mpmath as mp
from . import kernel_reference as kr,process_reference as pr,head_reference as hr
from models_v2.gl3v.gibrid import a1_kernel840 as pk,a1_process840 as pp,a1_head840 as ph

DOC=Path(__file__).resolve().parent


def near(a,b,tol=1e-11):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape
    finite=np.isfinite(a);np.testing.assert_array_equal(finite,np.isfinite(b))
    if finite.any():
        delta=abs(a[finite]-b[finite]);scale=np.maximum(abs(b[finite]),1e-300)
        assert delta.max()<=tol and np.max(delta/scale)<=tol,(delta.max(),np.max(delta/scale))


def main():
    names=tuple(['IRAO']+[f'PURE_{i:02}' for i in range(1,17)])
    civil=np.arange(np.datetime64('2014-01-01'),np.datetime64('2015-01-01'))
    dates=[];values=[]
    for i in range(17):
        mask=(np.arange(len(civil))+i)%23!=0
        d=civil[mask];j=np.arange(len(d))
        q=(1+i*.03)*(1+.2*np.sin(j*.16)+.4*(j%15<5))
        if i==16:d,q=d[-18:],q[-18:]
        elif i%3==0:q=q.copy();q[100]=0.;q[140]=np.nan
        dates.append(d);values.append(q)
        expected=pr.history(names[i],d,q)
        got=pp.history(names[i],d,q)
        for col in (2,3,4):np.testing.assert_array_equal(expected[col],got[col])
    model=pp.fit(names,dates,values,'2015-01-01');own=pr.fit(names,dates,values,'2015-01-01')
    assert model['ready'] and own['ready']
    for key in ('counts','active','state_cold','civil_counts','pair_i','pair_next_date','pair_e','pair_age','pair_en','filtered_counts'):
        np.testing.assert_array_equal(model[key],own[key])
    for key in ('ell','pi','pair_reward','pair_weight'):near(model[key],own[key])
    assert model['pair_D']==own['pair_D']
    for key in own['kernel']:near(model['kernel'][key],own['kernel'][key])
    axis=np.array(['2015-01-01','2015-01-02','2015-01-03'],dtype='datetime64[D]')
    extended_d=[np.r_[d,axis] for d in dates]
    extended_q=[np.r_[q,[8.+i,1.,2.]] for i,q in enumerate(values)]
    q=pp.query(model,extended_d,extended_q,axis);r=pr.query(own,names,extended_d,extended_q,axis)
    for key in ('reason','state'):np.testing.assert_array_equal(q[key],r[key])
    np.testing.assert_array_equal(np.isnat(q['last_date']),np.isnat(r['last_date']))
    good=~np.isnat(q['last_date']);np.testing.assert_array_equal(q['last_date'][good],r['last_date'][good])
    near(q['mu'],r['mu'])
    early=pp.query(model,dates,values,axis[:1]);near(early['mu'],q['mu'][:1])
    assert not model['active'][16] and (q['reason'][:,16]==2).all()
    # Full/individual reward pseudo-measure directly, including sparse cells.
    for e in (0,1):
        for group in range(5):
            count=own['kernel']['count'][e,group];total=own['kernel']['total'][e,group]
            for dest in (0,1):
                node=kr.NODES.index((e,1 if group==0 else 2 if group==1 else 3 if group==2 else 6 if group==3 else 11))
                target=dest*11+(min(kr.NODES[node][1]+1,11) if e==dest else 1)-1
                expected=(total[dest]+22*own['kernel']['pc'][e,dest]*own['kernel']['mc'][e,dest])/(sum(count)+22)
                near(own['kernel']['r'][2,node,target],expected)
    max_beta=0.;fits=0;free=0
    for m in (9,17):
        index=[];origin=[]
        for i in range(m):
            for t in range(26+i%5):index.append(i);origin.append(t+i)
        if m==9:
            for t in range(5):index.append(16);origin.append(900+t)
        index=np.array(index);origin=np.array(origin)
        x=np.column_stack((np.sin(origin*.23+index*.17),np.cos(origin*.31-index*.11),np.sin(origin*.53+index*.33)))
        ratio=np.exp(.1*x[:,0]+.13*x[:,2]+.01*index)
        primary=[ph.design(index,origin,x,rule) for rule in ph.RULES]
        independent=[hr.design(index,origin,x,rule) for rule in ph.RULES]
        for got,ref in zip(primary,independent):
            for key in ('take','ids'):np.testing.assert_array_equal(got[key],ref[key])
            for key in ('x','weights','pen','helmert'):near(got[key],ref[key])
            assert got['D']==ref['D'] and got['D']>max(np.bincount(index)[got['ids']])
        rg,rr=ph.rank_gate(*primary),hr.rank(*independent)
        assert rg['passed'] and rr['passed'];near(rg['reference'],rr['reference']);near(rg['tau'],rr['tau'])
        parameters={}
        for got,ref in zip(primary,independent):
            y=ratio[ref['take']]
            beta,cert=ph.solve(got['x'],y,got['weights'],got['pen'])
            trueg=hr.mp_gradient(ref['x'],y,ref['weights'],ref['pen'],beta)
            assert max(abs(z) for z in trueg)<=mp.mpf('1e-11')
            reference=hr.solve(ref['x'],y,ref['weights'],ref['pen'])
            delta=max(abs(float(a)-float(b)) for a,b in zip(beta,reference));max_beta=max(max_beta,delta)
            assert delta<=1e-11
            parameters[got['rule']]=ph.unpack(beta,got);fits+=1;free+=len(beta)
        queryx=np.column_stack((np.sin(np.arange(17)),np.cos(np.arange(17)),np.sin(np.arange(17)*.3)))
        queryx[0]=np.nan;ready=np.arange(17)!=0;anchor=np.linspace(1.,3.,17)
        issued,eta=ph.predict(parameters,anchor,np.arange(17),queryx,ready)
        expected=np.broadcast_to(anchor,(4,17)).copy()
        for pos,rule in enumerate(ph.RULES):
            private,shared=parameters[rule]
            width={'C':1,'H':2,'S':3}[rule]
            for i in range(1,17):
                b=private[i]+shared[0]+sum(shared[j+1]*queryx[i,j] for j in range(width))
                expected[pos,i]*=np.exp(min(.5,max(-.5,b)))
                if rule=='S':
                    neutral=b-shared[-1]*queryx[i,2]
                    expected[3,i]*=np.exp(min(.5,max(-.5,neutral)))
        near(issued,expected)
    result=dict(passed=True,scope='PURE_INDEPENDENT_NUMERICAL_A1_REFERENCES',
        primary_source_reads=0,independent_source_reads=0,historical_fit=0,quality=0,
        kernel_state_process_presence=True,joint_prior_direct_R=True,physical_prefix_query=True,
        inactive_n0_fixed17=True,head_unionD=True,rank_geometry=True,own_root_mp55_head_minima=True,
        head_fits=fits,free_coordinates=free,max_beta_abs_error=max_beta,
        samefit_K_cap_commononly=True)
    path=DOC/'reference_validation.json'
    if '--check' in sys.argv:
        old=json.loads(path.read_text());assert {k:v for k,v in old.items() if k!='max_beta_abs_error'}=={k:v for k,v in result.items() if k!='max_beta_abs_error'}
        assert result['max_beta_abs_error']<=1e-11
    else:
        with path.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
