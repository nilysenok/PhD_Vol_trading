"""Review regression cases on manufactured histories; no source access."""
from dataclasses import replace
import math
import numpy as np
from .controller import Controller
from .ledger import NAMES
from .synthetic import policies,quotes


def rejects(call):
    try:call()
    except (ValueError,TypeError):return
    raise AssertionError('Contract mutation accepted')


def main():
    task=(NAMES[0],1);p=policies();c=Controller(p,2)
    x=np.array([0.,1.]);value=np.array(1.);q=quotes(task,0)
    q[0]=replace(q[0],value=value)
    c.decide('first',task,0,'full',q,x,'ctx','RVv1')
    x[:]=99;value[...]=7
    issue=c.ledger.issues['first']
    assert issue.context==(0.,1.) and issue.anchor.value==1 and type(issue.anchor.value) is float
    try:c.ledger.issues['first']=None
    except TypeError:pass
    else:raise AssertionError('Mutable issue view')
    rejects(lambda:c.decide('other-key',task,0,'full',quotes(task,0),[0.,1.],'ctx','RVv1'))
    for context in (1.,[[0.,1.]],[0.]):
        rejects(lambda:c.decide('bad-schema',task,1,'full',quotes(task,1),context,'ctx','RVv1'))
    bad=dict(p);bad[task]=replace(p[task],features=(2,))
    rejects(lambda:Controller(bad,2))
    own=quotes(task,2)[-1]
    assert own.eligible(task,2,'full')
    assert not replace(own,available_phase='LATE').eligible(task,2,'full')
    c.observe('first',5,6,'I09',1.4,True,'fixed-H152','RVv1')
    try:c.ledger.receipts['first']=None
    except TypeError:pass
    else:raise AssertionError('Mutable receipt view')
    # Distinct issuance origins may share a physical target; support is not row count.
    a=Controller(p,2);b=Controller(p,2)
    for obj in (a,b):
        for origin,target in ((0,5),(10,15),(20,25)):
            obj.decide(origin,task,origin,'full',quotes(task,origin),[0.,0.],'ctx','RVv1')
            obj.observe(origin,target,target+1,'I09',1.4,True,'fixed-H152','RVv1')
    for origin in (1,2,3,4):
        b.decide(origin,task,origin,'full',quotes(task,origin),[0.,0.],'ctx','RVv1')
        b.observe(origin,5,6,'I09',1.4,True,'fixed-H152','RVv1')
    f=a.decide('now',task,40,'full',quotes(task,40),[0.,0.],'ctx','RVv1')
    g=b.decide('now',task,40,'full',quotes(task,40),[0.,0.],'ctx','RVv1')
    for field in ('effective_clusters','pooling','variance','lower','upper'):
        assert math.isclose(f['risk'][field],g['risk'][field],rel_tol=1e-14,abs_tol=1e-14),field
    print('PASS immutable snapshots/views, semantic duplicates, schema, held09, same-target cluster proxy; source0')


if __name__=='__main__':main()
