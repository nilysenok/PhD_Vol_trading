"""Recompute the admission gates from published development rows only."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(n,name):
    return pd.read_csv(ROOT/f'early_{n}/{name}.csv',float_precision='round_trip')


def admission(n):
    v = read(n,'validation').merge(read(n,'unbounded'),on=KEYS,validate='1:1')
    cols = KEYS+['n','zeros','names','control','v0']
    prev = read(n-1,'validation')
    pd.testing.assert_frame_equal(v[cols],prev[cols],check_exact=True)
    v['old'] = prev.model
    v['win'] = v.model.lt(v[['control','v0','diagonal','loss','old']].min(axis=1))
    if n in (581,582):
        older = read(579,'validation')
        pd.testing.assert_frame_equal(v[cols],older[cols],check_exact=True)
        v['win'] &= v.model.lt(older.model)
    d = read(n,'diagnostics')
    dec = read(n,'decomposition').set_index(['branch','h','rule'])
    assert len(v)==162 and len(d)==306 and len(dec)==30
    assert not d.duplicated(['branch','h','k','ticker']).any()
    direction = np.sign(d.beta)
    if n in (570,571,579,580,581,582,583,584,585,586,587,588,589,590):
        direction = direction.where(d.beta.abs()>1.e-12,0)
    assert d.sign.eq(direction).all()
    assert d[['changed','changed_t','changed_v']].le(d.available,axis=0).all(axis=None)
    records = []
    for (branch,h,k),group in v.groupby(['branch','h','k']):
        outer = '2016' if branch=='full' else '2018'
        q = group[group.block.str.contains('Q')]
        assert len(q)==(4 if branch=='full' else 12)
        tick = d[(d.branch==branch)&(d.h==h)&(d.k==k)]
        ok = (group.loc[group.block.eq(outer),'win'].item() and q.win.sum()*4>=3*len(q)
              and dec.loc[(branch,h,f'P{k}'),'personal']<dec.loc[(branch,h,'I'),'personal']
              and tick.sign.gt(0).sum()>=9 and tick.changed_v.gt(0).sum()>=9)
        records.append((branch,h,k,q.win.sum(),ok))
    return pd.DataFrame(records,columns=['branch','h','k','wins','passed'])


def test_decision564():
    result = admission(564)
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':2,'full':0}
    assert not result.groupby(['h','k']).passed.all().any()


def coefficients(n,widths):
    full = pd.read_csv(ROOT/f'deep_{n}/COEF.csv',float_precision='round_trip')
    early = read(n,'COEF')
    assert len(full)==45*459 and len(early)==13*459
    assert full.groupby('cut').size().eq(459).all()
    pd.testing.assert_frame_equal(full.iloc[:len(early)],early,check_exact=True)
    assert not full.duplicated(['cut','h','ticker','k','model']).any()
    assert full.active.eq((full.eligible>=22)&full.c.gt(0.)).all()
    z = full.loc[full.active]
    assert z.prior.eq(0.).all()
    width = z.filter(regex=r'^b\d+$').notna().sum(axis=1)
    assert (width==(z.k.map(widths)-z.model.eq('V').astype(int))).all()


def test_coefficient_prefix564():
    coefficients(564,{5:16,22:16,63:17})


def test_decision565():
    result = admission(565)
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':4,'full':0}
    assert not result.groupby(['h','k']).passed.all().any()
    coefficients(565,{5:13,22:17,63:17})


def test_decision566():
    result = admission(566)
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    assert not result.groupby(['h','k']).passed.all().any()
    coefficients(566,{5:13,22:13,63:16})


def test_decision567():
    result = admission(567)
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    assert not result.passed.any()
    np.testing.assert_array_equal(read(566,'unbounded').loss,read(567,'unbounded').loss)
    z = read(567,'diagnostics').query('branch=="T2019" and k==22')
    assert len(z)==51 and z.beta.eq(0.).all()


def test_decision569():
    result = admission(569)
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    assert not result.passed.any()
    z = read(569,'diagnostics').query('h==22 and k==22')
    assert z.beta.gt(0.).groupby(z.branch).sum().tolist()==[6,6]


def test_decision570():
    result = admission(570)
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    assert not result.passed.any()
    z = read(570,'COEF')
    assert len(z)==13*459
    assert not z.duplicated(['cut','h','ticker','k','model']).any()
    assert z.active.eq((z.eligible>=22)&z.c.gt(0.)).all()
    active = z.loc[z.active]
    width = active.filter(regex=r'^b\d+$').notna().sum(axis=1)
    expected = active.k.map({5:12,22:14,63:15})
    expected.loc[active.model.eq('V')&active.k.eq(22)] = 0
    expected.loc[active.model.eq('V')&active.k.eq(5)] = 11
    pd.testing.assert_series_equal(width,expected,check_names=False)
    assert active.loc[active.k.ne(63)|active.model.eq('V'),'prior'].eq(0.).all()
    assert active.loc[active.k.ne(5),'residual'].abs().le(1.e-10).all()
    for _,g in active.query('k==63 and model!="V"').groupby(['cut','h','model']):
        assert g.prior.nunique()==1
        assert g.prior.abs().le(17/18).all() and g.b14.abs().le(1.).all()


def test_decision571():
    result = admission(571)
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':2,'full':1}
    assert not result.passed.any()
    z = read(571,'COEF')
    assert len(z)==13*459
    assert not z.duplicated(['cut','h','ticker','k','model']).any()
    assert z.active.eq((z.eligible>=22)&z.c.gt(0.)).all()
    active = z.loc[z.active]
    width = active.filter(regex=r'^b\d+$').notna().sum(axis=1)
    expected = active.k.map({5:13,22:17,63:16}).where(active.model.ne('V'),0)
    pd.testing.assert_series_equal(width,expected,check_names=False)
    assert active.prior.eq(0.).all() and active.residual.abs().le(1.e-10).all()
    v = read(571,'validation')
    np.testing.assert_array_equal(v.v0,read(571,'unbounded').loss)
    d = read(571,'diagnostics')
    assert d.query('h==22').groupby(['branch','k']).available.sum().tolist()==[3807,3423,3807,3664,3175,3664]


def test_decision573():
    result = admission(573)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':2,'full':1}
    c = read(573,'COEF')
    active = c[c.active]
    assert len(c)==13*459
    assert (active[['b1','b2','b3','b4']].sum(axis=1)==active.eligible).all()
    assert active[['b5','b6','b7','b8']].gt(0).all(axis=None)
    v = active[active.model=='V']
    assert v.b5.eq(v.b6).all() and v.b7.eq(v.b8).all() and v.b9.eq(0.).all()


def test_decision574():
    result = admission(574)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    c = read(574,'calibration')
    assert len(c)==162 and not c.duplicated(KEYS).any()
    assert c.high.between(0,c.n).all()
    z = c[c.k!=5]
    assert z.brier.eq(z.brier_t).all() and z.p.eq(z.q).all()
    out = c[(c.k==5)&c.block.isin(['2016','2018'])]
    assert len(out)==6 and out.brier.gt(out.brier_t).all()
    p = read(574,'COEF')
    a = p[p.active]
    assert (a.b1+a.b2).eq(a.n).all()
    assert a.b14.gt(0.).all() and a.b15.gt(0.).all()
    assert a.b0.eq(0.).eq(a.model.eq('T')).all()
    assert a.b16.eq(a.b15-a.b14).all()


def test_decision575():
    result = admission(575)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':3,'full':0}
    p = read(575,'COEF')
    a = p[p.active]
    assert len(p)==13*459
    assert (a.b0+a.b1).eq(a.eligible).all()
    assert a.b3.gt(0.).all() and a.b4.gt(0.).all()
    assert a.b5.eq(a.b4-a.b3).all()
    d = read(575,'diagnostics').query('h==22 and k==5')
    assert len(d)==34 and d.sign.eq(-1).all()


def test_decision576():
    result = admission(576)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    p = read(576,'COEF')
    a = p[p.active]
    assert (a.b0+a.b1).eq(a.eligible).all()
    np.testing.assert_allclose(a.b5+a.b6+a.b7,a.b8,atol=1.e-11,rtol=0.)
    assert a.b14.gt(0.).all() and a.b15.gt(0.).all()
    h = a.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert len(h)==102 and h.b13.eq(1.).all() and h.b5.lt(0.).all()
    assert h.b8.lt(0.).all()


def test_decision577():
    result = admission(577)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':2,'full':1}
    p = read(577,'COEF')
    assert len(p)==13*459 and p.active.all()
    assert (p.b3+p.b4).eq(p.b2).all()
    assert p.b14.gt(0.).all() and p.b15.gt(0.).all()
    h = p.query("model=='P' and h==22")
    assert h[h.cut<'2015-07-01'].b16.eq(0.).all()
    v = h[h.cut.isin(['2016-01-01','2018-01-01'])]
    assert len(v)==102 and v.b16.ne(0.).all() and v.b13.eq(1.).all()
    assert v.groupby(['cut','k']).b16.sum().abs().max()<1.e-12


def test_decision578():
    result = admission(578)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    for table,field in [('validation','diagonal'),('unbounded','loss')]:
        g = read(578,table).groupby(['branch','block','h'])[field].nunique()
        assert len(g)==54 and g.eq(1).all()
    p = read(578,'COEF')
    a = p[p.active]
    assert (a.b0+a.b1).eq(a.eligible).all()
    assert a.b5.eq(a.b4-a.b3).all()
    h = a.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert h.groupby(['cut','k']).b1.sum().tolist()==[1531,1214,1630,4506,4393,4775]
    assert h.groupby(['cut','k']).b5.apply(lambda x:(x>0).sum()).tolist()==[0,1,2,4,4,4]


def test_decision579():
    result = admission(579)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    for table,field in [('validation','diagonal'),('unbounded','loss')]:
        g = read(579,table).groupby(['branch','block','h'])[field].nunique()
        assert len(g)==54 and g.eq(1).all()
    p = read(579,'COEF')
    a = p[p.active]
    counts = ['b0','b1','b2','b3']
    assert a[counts].sum(axis=1).eq(a.eligible).all()
    h = a.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert h[counts].size==408 and h[counts].min().min()==1
    assert h.groupby(['cut','k']).eligible.sum().tolist()==[3347]*3+[11286]*3
    assert a[['b5','b6','b7','b8']].min().min()>0.
    assert (a.b9==.5*((a.b6-a.b5)+(a.b8-a.b7))).all()


def test_decision580():
    result = admission(580)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    d = read(580,'diagnostics')
    g = d.sign.gt(0.).groupby([d.h,d.k,d.branch]).sum()
    assert g.groupby(level=0).min().lt(9).all()
    pd.testing.assert_frame_equal(read(580,'COEF'),read(579,'COEF'),check_exact=True)
    t = read(580,'interaction')
    assert list(t.active)==[3434,3927] and list(t.n)==[3910,3944]
    assert t.identity_max.lt(1.e-13).all()
    v = read(580,'validation').merge(read(580,'unbounded'),on=KEYS)
    a = v[v.block.isin(['2016','2018'])&v.h.eq(22)]
    for _,b in a.groupby('branch'):
        assert b.diagonal.nunique()==b.loss.nunique()==1
    w = a.pivot(index='block',columns='k',values='model')
    delta = (a.diagonal+a.loss).groupby(a.block).first()-w[5]-w[22]
    np.testing.assert_allclose(delta,t.cross,atol=1.e-13,rtol=0.)


def test_decision581():
    result = admission(581)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':2,'full':1}
    p = read(581,'COEF')
    a = p[p.active]
    assert len(p)==5967 and len(a)==5922
    assert a.b3.gt(0.).all() and a.b4.gt(0.).all()
    np.testing.assert_allclose(a.b4/(a.b3+a.b4),a.b7,rtol=0.,atol=1.e-14)
    np.testing.assert_allclose(np.log(a.b9/a.b8),a.b10,rtol=0.,atol=1.e-14)
    h = a.query("model=='P' and k==5 and h==22 and cut in ['2016-01-01','2018-01-01']")
    w = h.b3+h.b4
    assert len(h)==34 and 5.146<w.min()<5.148 and 16.387<w.max()<16.389
    for table,field in [('validation','diagonal'),('unbounded','loss')]:
        g = read(581,table).groupby(['branch','block','h'])[field].nunique()
        assert len(g)==54 and g.eq(1).all()


def test_decision582():
    result = admission(582)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    d = read(582,'diagnostics')
    g = d.sign.gt(0.).groupby([d.h,d.k,d.branch]).sum()
    assert g.groupby(level=0).min().lt(9).all()
    for f in ('COEF','validation','unbounded','diagnostics','interaction','decomposition'):
        assert (ROOT/f'early_582/{f}.csv').read_bytes()==(ROOT/f'early_580/{f}.csv').read_bytes()


def test_decision583():
    r = admission(583)
    assert not r.passed.any()
    assert r.groupby('branch').wins.max().to_dict()=={'T2019':2,'full':0}
    p = read(583,'COEF')
    a = p[p.active]
    assert a[['b0','b1','b2','b3']].sum(axis=1).eq(a.eligible).all()
    g = a.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert len(g)==102 and g[['b0','b1','b2','b3']].min().min()>0
    assert (g.b1+g.b2).groupby([g.cut,g.k]).sum().tolist()==[419,350,1866,1102,965,5059]
    v = read(583,'validation')
    b = v[v.block.isin(['2016','2018'])&v.k.eq(5)]
    assert b[b.h.eq(1)].model.lt(b[b.h.eq(1)].diagonal).all()
    assert b[b.h.eq(22)].model.gt(b[b.h.eq(22)].diagonal).all()


def test_decision584():
    result = admission(584)
    assert not result.passed.any()
    assert result.groupby('branch').wins.max().to_dict()=={'T2019':2,'full':0}
    p = read(584,'COEF')
    a = p[p.active]
    assert a[['b0','b1','b2','b3']].sum(axis=1).eq(a.eligible).all()
    g = a.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert len(g)==102 and g[['b0','b1','b2','b3']].min().min()>0
    assert g.groupby(['cut','k']).eligible.sum().tolist()==[4894]*3+[13462]*3
    d = read(584,'BITS')
    assert len(d)==102 and not d.duplicated(['end','ticker','h']).any()
    assert d.sha256.str.fullmatch('[a-f0-9]{64}').all()


def test_decision585():
    r = admission(585)
    assert not r.passed.any()
    assert r.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    p = read(585,'COEF')
    g = p.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert len(g)==102
    assert g.groupby(['cut','k']).eligible.sum().tolist()==[4916]*3+[13484]*3
    assert g.groupby(['cut','k'])[['b0','b1','b2','b3']].agg(lambda s:(s==0).sum()).sum(axis=1).tolist()==[0,0,8,0,0,1]
    d = read(585,'BITS')
    assert len(d)==34 and not d.duplicated(['end','ticker']).any()
    assert d.sha256.str.fullmatch('[a-f0-9]{64}').all()


def test_decision586():
    r = admission(586)
    assert not r.passed.any()
    assert r.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':0}
    p = read(586,'COEF')
    g = p.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert len(g)==102
    assert g.groupby(['cut','k']).eligible.sum().tolist()==[4912]*3+[13478]*3
    assert g.groupby(['cut','k'])[['b0','b1','b2','b3']].agg(lambda s:(s==0).sum()).sum(axis=1).tolist()==[0]*6
    d = read(586,'BITS')
    assert len(d)==34 and not d.duplicated(['end','ticker']).any()
    assert d.sha256.str.fullmatch('[a-f0-9]{64}').all()
    assert d.invalid.eq(0).all()


def test_decision587():
    r = admission(587)
    assert not r.passed.any()
    assert r.groupby('branch').wins.max().to_dict()=={'T2019':1,'full':1}
    p = read(587,'COEF')
    g = p.query("model=='P' and h==22 and cut in ['2016-01-01','2018-01-01']")
    assert len(g)==102
    assert g.groupby(['cut','k']).eligible.sum().tolist()==[3820]*3+[10983]*3
    assert g.groupby(['cut','k'])[['b0','b1','b2','b3']].agg(lambda s:(s==0).sum()).sum(axis=1).tolist()==[0]*6
    d = read(587,'BITS')
    assert len(d)==34 and not d.duplicated(['end','ticker']).any()
    assert d.sha256.str.fullmatch('[a-f0-9]{64}').all()
    assert d.groupby('end')[['base','dup','rev']].sum().values.tolist()==[[8564,239,240],[16393,419,434]]
    assert sorted(g.loc[~g.active,'eligible'])==[6]*3+[10]*3
    assert (g.loc[g.active,['b0','b1','b2','b3']]>0).all(axis=None)
