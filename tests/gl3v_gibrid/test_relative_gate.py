import numpy as np
import pandas as pd
from test_early564 import admission,read,KEYS


def gate(n):
    v = read(n,'validation').merge(read(n,'unbounded'),on=KEYS,validate='1:1')
    cols = KEYS+['n','zeros','names','control','v0']
    prev = read(n-1,'validation')
    pd.testing.assert_frame_equal(v[cols],prev[cols],check_exact=True)
    v['old'] = prev.model
    v = v.merge(read(n,'transfer'),on=KEYS,validate='1:1')
    v['use'] = v.model.lt(v[['control','v0','diagonal','loss','old']].min(axis=1))
    v['robust'] = v.worst.lt(0)
    for k in ('5','22'):
        diff = v['new'+k]-v['a'+k]
        np.testing.assert_allclose(diff,v['K'+k]+v.H,rtol=0.,atol=1.e-11)
        assert (diff<v.worst+1.e-11).all()
        v['robust'] &= (diff<0)&v['p'+k].lt(v['t'+k])
    v['joint'] = v.use&v.robust
    if n in (589,590):
        prev_transfer = read(588,'transfer')
        pd.testing.assert_frame_equal(prev_transfer[KEYS],v[KEYS],check_exact=True)
        for k in ('5','22'):
            v['robust'] &= v['new'+k].lt(prev_transfer['new'+k])
        v['use'] &= v.model.lt(read(587,'validation').model)
        v['joint'] = v.use&v.robust
    if n==590:
        r = read(589,'transfer')
        pd.testing.assert_frame_equal(r[KEYS],v[KEYS],check_exact=True)
        tables = read(n,'CONTROLS').pivot(index=KEYS+['anchor'],columns='method',values='loss')
        both = tables.WE.lt(tables.W).groupby(KEYS).all()
        assert len(both)==len(v)
        v['increment'] = both.reindex(pd.MultiIndex.from_frame(v[KEYS])).values
        for k in ('5','22'):
            v['robust'] &= v['new'+k].lt(r['new'+k])
        v['use'] &= v.model.lt(read(588,'validation').model)
        v['joint'] = v.use&v.robust&v.increment
    old = admission(n)
    support = read(n,'support')
    out = []
    for (branch,h,k),group in v.groupby(['branch','h','k']):
        outer = '2016' if branch=='full' else '2018'
        q = group[group.block.str.contains('Q')]
        wins = q.joint.sum()
        keep = old.loc[old.branch.eq(branch)&old.h.eq(h)&old.k.eq(k),'passed'].item()
        ok = keep and group.loc[group.block.eq(outer),'joint'].item() and wins*4>=3*len(q)
        active = support.loc[support.branch.eq(branch)&support.h.eq(h)&support.k.eq(k)]
        assert len(active)==17
        ok = ok and active.changed_r.gt(0).sum()>=9
        out.append(dict(branch=branch,h=h,k=k,wins=wins,passed=ok))
    return v,pd.DataFrame(out)


def test_gate588():
    v,rows = gate(588)
    assert len(v)==162 and not rows.passed.any() and rows.wins.eq(0).all()
    data = read(588,'support')
    assert len(data)==306 and not data.duplicated(['branch','h','k','ticker']).any()
    extra = data[data.distinct.gt(4)]
    assert list(extra[['branch','h','k','ticker']].itertuples(index=False,name=None))==[('full',22,5,'TATN')]
    h = v[v.block.isin(['2016','2018'])&v.h.eq(22)&v.k.eq(63)]
    assert len(h)==2 and h.new5.lt(h.a5).all() and h.new22.gt(h.a22).all()
    assert h[['moment5','moment22','worst']].gt(0).all(axis=None)
    d = read(588,'BITS')
    assert len(d)==34 and not d.duplicated(['end','ticker']).any()
    assert d.sha256.str.fullmatch('[a-f0-9]{64}').all()


def test_gate589():
    v,rows = gate(589)
    assert len(v)==162 and not rows.passed.any() and rows.wins.eq(0).all()
    from models_v2.gl3v.gibrid.transfer_register588 import cross
    assert len(cross(589).splitlines())==649
    s = read(589,'support')
    assert len(s)==306 and not s.duplicated(['branch','h','k','ticker']).any()
    assert s[s.h.eq(22)&s.k.eq(63)].changed_r.eq(0).all()
    a = v[v.block.isin(['2016','2018'])&v.h.eq(22)&v.k.eq(5)]
    assert list(a.worst.lt(0))==[False,True]


def test_gate590():
    from models_v2.gl3v.gibrid.transfer_register588 import cross
    v,rows = gate(590)
    assert len(v)==162 and not rows.passed.any() and rows.wins.eq(0).all()
    assert len(cross(590).splitlines())==1945
    p = read(590,'PROJ')
    assert len(p)==1989 and not p.duplicated(['cut','h','k','ticker']).any()
    for col in ('last_s','last_tp'):
        active = p[p[col].notna()]
        assert (active[col]<active.cut).all()
    assert (p[['I','G','D']].ge(0)&p[['I','G','D']].le(1)).all(axis=None)
    assert p.loc[p.n.eq(0),['I','G']].eq(0.).all(axis=None)
    outer = v.query("h==22 and block in ['2016','2018']")
    assert len(outer)==6 and outer.worst.ge(0).all()
    assert outer.query("block=='2016'").increment.sum()==0
    assert outer.query("block=='2018'").increment.sum()==2
    s = read(590,'support')
    assert len(s)==306 and not s.duplicated(['branch','h','k','ticker']).any()
    assert s.clips.ge(0).all() and s.ready.le(s.active).all()
    assert s[s.h.eq(22)].clips.eq(0).all()
