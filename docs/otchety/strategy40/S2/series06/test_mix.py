"""A rejected earlier opportunity cannot depend on a later shock."""
import numpy as np
from series04.test_holds import example,Scenario


def test_priority_locks_until_next_date_after_deadline_even_if_unfilled():
    from .rules292 import merge
    from .verify_mix import merged
    p,a=example()
    t=a.copy()
    t[[121,124,125],0]=True
    a[129,0]=True
    x=merge(p,a,t)
    assert np.array_equal(x,merged(p,a,t))
    assert np.flatnonzero(x[:,0]).tolist()==[120,125] and x[120,0]==1 and x[125,0]==2
    a[120,0]=False
    assert merge(p,a,t)[120,0]==2


def test_day_uses_only_previous_n_reserve_and_honors_shortened_horizon():
    from .rules293 import wait,recent
    p,a=example()
    y=np.zeros_like(a)
    y[123:126,0]=True
    old=recent(a,5)
    assert not old[120,0] and old[125,0] and not old[126,0]
    b,h=wait(a,y)
    assert b.sum()==1 and b[123,0] and h[123,0]==62
    y[123,0]=False
    assert not wait(a,y)[0].any()


def test_repeat_needs_previous_sale_and_c_does_not_move_to_later_day():
    from .rules294 import assign,prepare
    from book import FIELDS
    p,a=example()
    y=np.zeros_like(a)
    y[123,0]=True
    f=y.copy()
    f[122,0]=True
    assert assign(p,a,1,'C',y,f)[0].sum()==1
    code,due,parent=assign(p,a,1,'A',y,f)
    assert code[123,0]==3 and due[123,0]==62
    p.episode={'A':parent}
    p.origin={'A':code}
    p.release={'A':parent+4}
    earlier=np.zeros(1,dtype=FIELDS)
    row={'day':3,'j':0}
    prepare(p,'A',row,Scenario(),earlier)
    assert row['effective']==0
    earlier['q']=1
    earlier['sell']=170
    prepare(p,'A',row,Scenario(),earlier)
    assert row['effective']==0
    earlier['sell']=62
    prepare(p,'A',row,Scenario(),earlier)
    assert row['effective']==1 and row['episode']==0
