"""Manufactured51-task histories only; no source/model/closed readers."""
from dataclasses import replace
from copy import deepcopy
import math
import numpy as np
from .ledger import Policy,Quote,NAMES,TASKS
from .controller import Controller,action


def policies():
    p=Policy((0,),(1.,),'GAUSSIAN',0.,None,.1,.001,1.,.01,2,2,'NONE',('K14','LG','DYN842_J'),False)
    result={task:p for task in TASKS}
    result[NAMES[1],5]=replace(p,features=(1,),kernel='LAPLACE',memory_rate=.03,window_days=40,barrier=.2)
    result[NAMES[2],22]=replace(p,experts=(),allow_error=False)
    return result


def quotes(task,origin,branch='full',values=(1.,.8,1.1,1.3),group='Haccepted'):
    profiles=('H152','K14','LG','DYN842_J')
    return [Quote(task,origin,branch,a,v,'fixed-'+a,group if a=='H152' else 'expert',
        'I09_HELD' if a=='DYN842_J' else 'LATE',origin,'I09' if a=='DYN842_J' else 'LATE',True) for a,v in zip(profiles,values)]


def teach(c,task,ratio,count=12,branch='full',start=0):
    for k in range(count):
        origin=start+3*k;key=(task,origin,branch)
        c.decide(key,task,origin,branch,quotes(task,origin,branch),[0.,0.],'ctx','RVv1')
        c.observe(key,origin+1,origin+2,'I09',ratio,True,'fixed-H152','RVv1')


def main():
    p=policies();c=Controller(p,2);up=(NAMES[0],1);down=(NAMES[1],5);anchor=(NAMES[2],22)
    teach(c,up,1.5);teach(c,down,.65);teach(c,anchor,1.5)
    a=c.decide('up',up,50,'full',quotes(up,50),[0.,0.],'ctx','RVv1')
    b=c.decide('down',down,50,'full',quotes(down,50),[0.,0.],'ctx','RVv1')
    h=c.decide('anchor',anchor,50,'full',quotes(anchor,50),[0.,0.],'ctx','RVv1')
    assert a['selected']=='DYN842_J' and a['forecast']>1 and 0<a['weight']<1
    assert b['selected']=='K14' and b['forecast']<1 and h['forecast']==1
    assert p[up].features!=p[down].features and p[up].kernel!=p[down].kernel and p[up].barrier!=p[down].barrier
    # No H152 archive: no synthetic LJ substitution and no risk feedback.
    absent=c.decide('absent',up,60,'full',quotes(up,60)[1:],[0.,0.],'ctx','RVv1')
    assert absent['forecast'] is None and absent['status']=='UNAVAILABLE_H152'
    wrong=[replace(q,clock='I09_HELD',available_phase='I09') if q.profile=='H152' else q for q in quotes(up,61)]
    assert c.decide('wrong09',up,61,'full',wrong,[0.,0.],'ctx','RVv1')['forecast'] is None
    assert c.decide('Tmissing',up,60,'T2019',quotes(up,60),[0.,0.],'ctx','RVv1')['forecast'] is None
    assert c.decide('newgroup',up,62,'full',quotes(up,62,group='NEW'),[0.,0.],'ctx','RVv1')['forecast']==1
    # Same-day target receipt and future receipts cannot affect the current origin.
    left=Controller(p,2);right=Controller(p,2)
    for obj in (left,right):
        obj.decide('old',up,0,'full',quotes(up,0),[0.,0.],'ctx','RVv1')
    left.observe('old',10,10,'LATE',9.,True,'fixed-H152','RVv1')
    x=left.decide('now',up,10,'full',quotes(up,10),[0.,0.],'ctx','RVv1')
    y=right.decide('now',up,10,'full',quotes(up,10),[0.,0.],'ctx','RVv1')
    assert x['forecast']==y['forecast']==1
    future=deepcopy(c);future.observe('up',51,90,'LATE',999.,True,'fixed-H152','RVv1')
    q1=c.decide('beforefuture',up,55,'full',quotes(up,55),[0.,0.],'ctx','RVv1')
    q2=future.decide('beforefuture',up,55,'full',quotes(up,55),[0.,0.],'ctx','RVv1')
    assert q1==q2
    # Unknown unused coordinate does not force all tasks into one feature set.
    assert c.decide('feature0',up,65,'full',quotes(up,65),[0.,np.nan],'ctx','RVv1')['forecast']>1
    assert c.decide('feature1',down,65,'full',quotes(down,65),[0.,np.nan],'ctx','RVv1')['forecast']==1
    # Beyond-bank scale: one declared error-calibration reuse, not a new expert source.
    error_p=policies();error_p[up]=replace(error_p[up],allow_error=True,barrier=.001)
    err=Controller(error_p,2);teach(err,up,2.,count=20)
    extended=err.decide('scale',up,80,'full',quotes(up,80,values=(1.,.9,1.05,1.1)),[0.,0.],'ctx','RVv1')
    assert extended['selected']=='OWN_ERROR' and extended['forecast']>1.1
    # Cluster proxy: duplicated peer tasks on the same market dates are not independent N.
    pool=policies();pool[up]=replace(pool[up],peers='ALL');few=Controller(pool,2);many=Controller(pool,2)
    for obj in (few,many):teach(obj,up,1.4)
    peer=(NAMES[3],1);teach(few,peer,1.1);teach(many,peer,1.1)
    for name in NAMES[4:]:teach(many,(name,1),1.1)
    f=few.decide('pool',up,60,'full',quotes(up,60),[0.,0.],'ctx','RVv1')['risk']
    g=many.decide('pool',up,60,'full',quotes(up,60),[0.,0.],'ctx','RVv1')['risk']
    assert f['pooling']>0 and math.isclose(f['variance'],g['variance'],abs_tol=1e-14)
    assert f['market_blocks']==g['market_blocks'] and g['peer_tasks']>f['peer_tasks']
    for task in sorted(TASKS):
        result=c.decide(('all51',task),task,100,'full',quotes(task,100),[0.,0.],'ctx','RVv1')
        assert result['forecast'] is not None
    for b0 in (-2.,-.3,0.,.4,2.):assert action(b0,.9,1.1,.1)[0]==0
    try:c.observe('up',51,52,'I09',1.,True,'WRONG','RVv1')
    except ValueError:pass
    else:raise AssertionError('Changed version accepted')
    try:c.decide('badphase',up,70,'full',quotes(up,70),[0.,0.],'ctx','RVv1',phase='I09')
    except ValueError:pass
    else:raise AssertionError('H15209 invented')
    print('PASS51 fake tasks/pastmaturity/version/phase/cold/family-feature-memory/shrink/cluster/error-envelope; source0')


if __name__=='__main__':main()
