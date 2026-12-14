from compare import *
text=(RES/'R9_FINDINGS.md').read_text()
trace=csv(P,'trace').set_index(['decoder','mode','step'])
assert len(trace)==126 and trace.max_lhs.max()<.999999999307
assert trace.feasible.eq(trace.loss<=D).all()
assert trace.bisect_feasible.eq(trace.loss<=D-1e-8).all()
ext=csv(P,'precision').set_index(['decoder','mode','step'])
assert (trace.loc[ext.index,'info']-ext['info']).abs().max()<1.2e-14
for row in csv(HERE,'summary').itertuples():
    a=' '.join(text.split())
    L=trace.loc[(row.decoder,row.mode,row.best_upper),'loss']
    label={'index':'Индекс','rank':'Ранг','grid':'Лог-сетка'}[row.decoder]
    label+=' '+{'all':'все','ticker':'имя'}[row.mode]+' '
    assert label+f'{row.b:.9f} {row.c:.6f} {L:.6f}'.replace('.',',') in a
    low=math.floor(1e6*row.lower)/1e6
    high=math.ceil(1e6*row.upper)/1e6
    assert label+f'{low:.6f} {high:.6f} {row.gap:.6f}'.replace('.',',') in a
    with np.load(P/f'{row.decoder}_{row.mode}.npz') as c:
        np.testing.assert_array_equal(c['counts'],[4284] if row.mode=='all' else [252]*17)
print('PASS 12 report rows, outward rounding, group counts, flags and precision diagnostics')
