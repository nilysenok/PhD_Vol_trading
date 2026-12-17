"""Invented-only 26-rule/M17/support fixtures; never loads source or forecasts."""
import numpy as np
import pandas as pd
from . import quality842 as q
from .adapter842.keys import schedule


def run():
    n=30;s=np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-01-31'))
    names=np.array(['name'+str(i) for i in range(17)]);lj=np.full((n,17),2.)
    pair=np.stack((lj,np.ones_like(lj)));active=np.ones(17,bool)
    assert len(q.RULES)==26 and len(q.REFS)==24
    result=q.support(pair,lj,active,True)
    assert result['active_names']==17 and result['counts']==[30]*17
    assert q.support(pair,lj,active,False)['active']==0
    assert q.support(np.stack((lj,lj)),lj,active,True)['active']==0
    # Same names must meet BOTH contrasts on the SAME cells.
    a=pair.copy();a[1,:15]=a[0,:15];a[1,15:]=lj[15:]
    assert q.support(a,lj,active,True)['active']==0
    b=pair.copy();b[1,:8]=b[0,:8]
    assert q.support(b,lj,active,True)['counts']==[22]*17
    b[1,8]=b[0,8];assert q.support(b,lj,active,True)['active']==0
    y=np.ones_like(lj);y[::7,0]=0.;y[::11,1]=-1.
    forecasts={name:lj.copy() for name in q.RULES};forecasts[q.CANDIDATE]=np.ones_like(lj)
    t=np.ones_like(lj);ledger=[];groups=[];flags=[];day_count=0
    for key in schedule():
        tag,block,h=key.split('_');context=dict(branch=tag,block=block,h=int(h))
        local,days,hashes=q.score(names,s,'Q' not in block,y,forecasts,t)
        assert len(local['ledger'])==26 and len(hashes)==26
        # Literal old target mask remains intact, including zero/negative cells.
        expected=q.metrics(y,lj)[1]
        assert local['ledger'][0]['loss']==expected['loss']
        for row in local['ledger']:ledger.append(dict(**context,**row))
        for row in local['groups']:groups.append(dict(**context,**row))
        flags.append(dict(**context,**result));day_count+=len(days)
    gates=q.support_gates(flags);decision=q.decisions(pd.DataFrame(ledger),pd.DataFrame(groups),pd.DataFrame(flags))
    assert len(ledger)==1404 and len(gates)==6 and all(g['passed'] for g in gates)
    assert len(decision)==6 and decision.passed.sum()==6 and day_count==6*24*n
    from .run842_evaluate import preflight
    for mode in ('support','quality'):
        try:preflight(mode)
        except PermissionError:pass
        else:raise AssertionError('default read was allowed')
    return dict(passed=True,synthetic_only=True,rules=26,competitors=24,ledger_rows=1404,gates=6,
                source_reads=0,forecast_payload_reads=0,current_Y_reads=0,actual_counter_changed=False)


if __name__=='__main__':print(run())
