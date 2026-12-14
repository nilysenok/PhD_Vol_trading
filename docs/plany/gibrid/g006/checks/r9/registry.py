from compare import *
inv=csv(RES,'inventory')
seed=csv(RES/'r1','roster').set_index('pravilo')
x=csv(P,'inputs').sort_values('position')
assert len(x)==1053 and x.rule.to_list()==inv.pravilo.to_list()
assert x.rows.eq(4284).all() and x.keys_match.all()
assert x.R1_sha.to_list()==seed.loc[x.rule].digest.to_list()
assert all(z.path==f'data/regen/gl3v_gibrid/krug_{z.n}/{z.rule}_T2019_h22.parquet' for z in x.itertuples())
groups=csv(P,'groups')
assert groups.n.eq(252).all() and len(groups)==groups.ticker.nunique()==17
reg=csv(P,'registry')
assert reg.decoder.to_list()==['index','rank','grid'] and reg.h.eq(22).all() and reg.period.eq('T2019').all()
assert reg[['attempts','pairs','bounds','aux_bc','diagnostic_numbers','full','forecast']].sum().tolist()==[3,3,12,12,24,0,0]
print('PASS 1053 inputs, 17x252, three diagnostic attempts, 3 T2019 pairs, 24 numbers and zero full')
key=['decoder','mode','step']
own=csv(HERE,'double_double_primary').set_index(key).sort_index()
author=csv(P,'precision').set_index(key).sort_index()
pd.testing.assert_index_equal(own.index,author.index)
for col in ('s','loss','info','dual','max_lhs'):
    same(own[col],author[col])
    print(col,float(abs(own[col]-author[col]).max()))
summary=csv(P,'summary').set_index(['decoder','mode'])
for row in summary.itertuples():
    assert 0<row.lower<row.upper<.1
    assert (row.gap>.01)==(row.Index==('index','all'))
for dec in ('index','rank','grid'):
    assert summary.loc[(dec,'ticker'),'upper']<summary.loc[(dec,'all'),'lower']
print('PASS 9 extrema and limits')
