"""Independent fixed-forecast loss/profile/refit/episode checks on invented data."""
from decimal import Decimal,localcontext
from hashlib import sha256
import math
import numpy as np
from docs.plany.gibrid.deep_841 import fixtures,block,losses,episodes


def close(a,b,tol=1e-11):np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def check():
    a,head,y,v=fixtures.example();out=block.analyze(a,head,y,v)
    ok=np.isfinite(y)&(y>0);w=np.broadcast_to(1/(17*ok.sum(0)),y.shape)
    close(out['original_weights'],w);np.testing.assert_array_equal(out['original_mask'],ok)
    s=np.broadcast_to(a['s'][:,None],y.shape)
    source=np.array([str(d)+'|'+sha256(str(version).encode()).hexdigest() if known else 'UNKNOWN_SOURCE'
        for d,version,known in zip(a['query_source_date'],a['query_source_snapshot_versions'],a['query_source_known'])])
    groups=dict(origin=s,target_date=v,origin_month=s.astype('datetime64[M]'),target_month=v.astype('datetime64[M]'),
        name=np.broadcast_to(a['names'],y.shape),source_update=np.broadcast_to(source[:,None],y.shape))
    for label,ci,bi in block.CONTRASTS:
        f=head['forecasts'][ci];g=a['query_LJ'] if bi is None else head['forecasts'][bi]
        b=np.zeros(y.shape);rho=np.zeros(y.shape);b[ok]=np.log(f[ok]/g[ok]);rho[ok]=y[ok]/g[ok]
        ordinary=np.zeros(y.shape);rr=y[ok]/f[ok]
        ordinary[ok]=w[ok]*(rr-np.log(rr)-rho[ok]+np.log(rho[ok]))
        row=out['contrasts'][label];close(row['cells']['ordinary_delta'],ordinary)
        linear=w*(rho-1)*b;cost=ordinary+linear
        close(row['cells']['linear_gain'],linear);close(row['cells']['convex_cost'],cost)
        for grouping,clock in groups.items():
            reported=row['profiles'][grouping]
            assert len(reported)==len(np.unique(clock[ok]))
            for r in reported:
                take=ok&(clock.astype(str)==r['group']);ww=w[take];r0=rho[take];bb=b[take]
                W=math.fsum(ww);A=math.fsum(ww*y[take]/f[take]);B=math.fsum(ww*r0);z=math.log(A/B)
                close(r['W'],W);close(r['profile'],W*z+math.fsum(ww*bb));close(r['scale'],A-B-W*z)
                close(r['ordinary'],math.fsum(ordinary[take]));assert r['n']==take.sum()
            close(sum(r['profile']+r['scale'] for r in reported),ordinary.sum())
        selected=ok&(b>0)&(rho<=1);literal=row['upward_correction_when_Y_le_control']
        assert literal['count']==selected.sum();close(literal['original_weight'],w[selected].sum())
        close(literal['ordinary_harm'],ordinary[selected].sum());assert literal['ordinary_harm']>=-1e-14
    c=out['contrasts']
    for key in ('logratio','ordinary_delta'):
        close(c['SLJ']['cells'][key],np.asarray(c['SL']['cells'][key])+c['LA']['cells'][key]+c['ALJ']['cells'][key])
        close(c['SLJ']['cells'][key],np.asarray(c['SK']['cells'][key])+c['KLJ']['cells'][key])
        close(c['LLJ']['cells'][key],np.asarray(c['LA']['cells'][key])+c['ALJ']['cells'][key])
    for label in ('SL','LA'):
        components=out['components'][label]
        raw=sum(components[k] for k in ('private','common','calendar','level','shape'))
        close(raw,components['raw_total']);close(raw+components['cap_residual'],components['actual'])
        close(components['actual'][head['query_ready']&ok],c[label]['cells']['logratio'][head['query_ready']&ok])
    for b in (-1.,-.01,-1e-15,0.,1e-15,.01,1.):
        with localcontext() as ctx:
            ctx.prec=80;x=Decimal.from_float(b);truth=(-x).exp()-1+x
        close(float(losses.remainder(np.array([b]))[0]),float(truth),1e-15)
    result=episodes.combine({'invented':out})
    assert result['H_vectors_pooled'] is False and result['cross_h_loss_pooled'] is False
    assert result['independence_claimed'] is False and result['new_candidates']==0
    return dict(passed=True,contrasts=7,profile_groupings=6,log_and_loss_telescoping=True,
        independent_direct_QLIKE=True,scalar_profile_scale=True,stable_small_action_cost=True,
        actual_source_reads=0,actual_HEAD_reads=0,actual_Y_reads=0,actual_loss_reads=0,new_fits=0)


if __name__=='__main__':print(check())
