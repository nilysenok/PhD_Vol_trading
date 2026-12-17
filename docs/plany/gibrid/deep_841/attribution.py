"""Frozen841 exact issued cap/linear components; no intermediate forecast scoring."""
import math
import numpy as np


def dot(x,y):
    if len(x)!=len(y):raise ValueError('841_DEEP_COMPONENT_WIDTH')
    return math.fsum(float(a)*float(b) for a,b in zip(x,y))


def raw(head,rule,index,z,c,q,u,active):
    private,shared=head[rule+'_private'],head[rule+'_shared']
    own=dot(z,private[index]) if active else 0.
    value=own+float(shared[0])+dot(c,shared[1:5])
    if rule!='A':value+=dot(q,shared[5:20])
    if rule=='S':value+=float(shared[20])*float(u)
    return value


def components(arrays,head):
    shape=arrays['query_LJ'].shape;ready=np.asarray(head['query_ready'],bool)
    policy=str(head['head_policy'])
    if policy!='FULL':
        if policy not in ('COLD_LJ','A_ONLY'):raise ValueError('841_DEEP_HEAD_POLICY')
        for r in range(1,4):np.testing.assert_array_equal(head['forecasts'][0],head['forecasts'][r])
        return dict(policy=policy,fitted_LS=False,SL=None,LA=None,SK=None)
    active=np.zeros(17,bool);active[arrays['active']]=True
    keys=('private','common','calendar','level','shape','raw_total','cap_residual','actual')
    result={label:{key:np.zeros(shape) for key in keys} for label in ('SL','LA')}
    result['SK']={key:np.zeros(shape) for key in ('shape','base','actual')}
    for t,i in zip(*np.where(ready)):
        z,c,q,u=arrays['query_z'][t,i],arrays['query_C'][t],arrays['query_level'][t],arrays['query_u'][t]
        values={r:raw(head,r,i,z,c,q,u,active[i]) for r in 'ALS'}
        for label,candidate,control,ci,bi in (('SL','S','L',2,1),('LA','L','A',1,0)):
            cp,cs=head[candidate+'_private'],head[candidate+'_shared']
            bp,bs=head[control+'_private'],head[control+'_shared']
            private=dot(z,cp[i]-bp[i]) if active[i] else 0.
            common=float(cs[0]-bs[0]);calendar=dot(c,cs[1:5]-bs[1:5])
            level=dot(q,cs[5:20]-(bs[5:20] if control!='A' else np.zeros(15)))
            shape_term=float(cs[20])*float(u) if candidate=='S' else 0.
            total=private+common+calendar+level+shape_term
            np.testing.assert_allclose(total,values[candidate]-values[control],atol=1e-11,rtol=0.)
            actual=float(np.clip(values[candidate],-.5,.5)-np.clip(values[control],-.5,.5))
            np.testing.assert_allclose(actual,np.log(head['forecasts'][ci,t,i]/head['forecasts'][bi,t,i]),atol=1e-11,rtol=0.)
            local=dict(private=private,common=common,calendar=calendar,level=level,
                shape=shape_term,raw_total=total,cap_residual=actual-total,actual=actual)
            for key,v in local.items():result[label][key][t,i]=v
        delta=float(head['S_shared'][20])*float(u);base=values['S']-delta
        actual=float(np.clip(values['S'],-.5,.5)-np.clip(base,-.5,.5))
        np.testing.assert_allclose(base,head['eta'][3,t,i],atol=1e-11,rtol=0.)
        np.testing.assert_allclose(actual,np.log(head['forecasts'][2,t,i]/head['forecasts'][3,t,i]),atol=1e-11,rtol=0.)
        for key,v in dict(shape=delta,base=base,actual=actual).items():result['SK'][key][t,i]=v
    result.update(policy=policy,fitted_LS=True)
    return result
