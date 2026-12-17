"""Invented-only group optimum/masks/issued baselines/overlap: no readers."""
import argparse
import math
import numpy as np
from . import budget_math as B


def check():
    mask=np.array([[True,False],[True,True],[False,True]])
    weights=np.array([[.25,99],[.25,.25],[87,.25]])  # Broadcast convention outside mask is NOT zero.
    rho=np.array([[2.,np.nan],[.5,1.],[0.,3.]])
    dates=np.array(['2016-01-04','2016-01-05','2016-01-06'],dtype='datetime64[D]')
    v=np.array([['2016-01-05','NaT'],['2016-01-06','2016-01-07'],['NaT','2016-01-08']],dtype='datetime64[D]')
    contrasts={}
    for label,b in (('ALJ',0.),('LLJ',.1),('SLJ',-.1),('KLJ',.2)):
        bb=np.full(mask.shape,np.nan);bb[mask]=b
        contrasts[label]={'cells':dict(rho=rho.copy(),logratio=bb)}
    data=dict(original_mask=mask,original_weights=weights,origin=dates,names=np.array(['A','B']),
        actual_target_dates=v,context={'key':'full_2016_1'},contrasts=contrasts)
    rows,groups,carriers=B.analyze('full_2016_1',data)
    assert len(rows)==5 and len(carriers)==4 and {r['partition'] for r in groups}=={'overall','origin','target_date','name'}
    for row in rows:
        assert row['cells']==4
        for key in ('origin','target_date','name'):
            assert row[key+'_oracle_gain']+1e-12>=row['overall_oracle_gain']
            assert row[key+'_oracle_gain']<=row['baseline_loss']+1e-12
    # Same grouped action absorbs a constant issued rescaling, not necessarily its full LJ gain.
    base,issued=rows[0],rows[2]
    assert abs(base['origin_oracle_loss']-issued['origin_oracle_loss'])<1e-12
    assert abs(base['name_oracle_loss']-issued['name_oracle_loss'])<1e-12
    assert B.groups(np.ones(3),np.ones(3)/3,np.array(['x']*3))[0]['oracle_gain']==0.
    for row in B.groups(np.array([1.+1e-9,1.-1e-9]),np.array([.4,.6]),np.array(['x','x'])):
        assert row['oracle_gain']>=0
        m=row['A']/row['W'];b=row['b'];r=np.array([1.+1e-9,1.-1e-9]);w=np.array([.4,.6])
        assert abs(sum(w*(r*(1-np.exp(-b))-b))-row['oracle_gain'])<1e-12
    overlap=B.overlaps(carriers+[(t,n,d,5) for t,n,d,h in carriers])
    assert overlap[0]['cell_members']==8 and overlap[0]['unique_name_target_episodes']==4 and overlap[0]['multiple_horizon_episodes']==4
    print('PASS budget fixedmask/nonzerooutside/NaNzerooutside/5issuedbases/4partitions/zero/stable/crossh; arrays invented only')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args();check()
