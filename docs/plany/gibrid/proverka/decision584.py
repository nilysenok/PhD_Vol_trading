from compare584 import ROOT,read,OUT
text=(ROOT/'early_584/DECISION.md').read_text().replace('−','-')
admission=read(ROOT/'proverka/ADMISSION_584.csv')
assert not admission.passed.any() and admission.full_quarters.max()==0 and admission.T2019_quarters.max()==2
v=read(OUT/'validation.csv');z=read(OUT/'decomposition.csv');c=read(OUT/'coef.csv')
for year,b,n,prev in [(2016,'full',4894,4921),(2018,'T2019',13462,13489)]:
 cut=f'{year}-01-01'
 for k in (5,22,63):
    p=c[(c.cut==cut)&(c.h==22)&(c.k==k)&(c.model=='P')]
    assert (p[['b0','b1','b2','b3']]>0).all().all() and len(p)==17
    for folder,expected in [(OUT,n),(ROOT/'proverka/early_583',prev)]:
        d=read(folder/'diagnostics.csv')
        assert d[(d.branch==b)&(d.h==22)&(d.k==k)].eligible.sum()==expected
    r=v[(v.branch==b)&(v.h==22)&(v.k==k)&(v.block==str(year))].iloc[0]
    personal=z[(z.branch==b)&(z.h==22)].set_index('rule').personal
    own=personal.loc[f'P{k}'];assert own>personal.loc['I']
    for value in (r.model-r.diagonal,r.model-r.unbounded,own):
        assert f'{value:.6f}'.replace('.',',') in text,value
    print(year,k,n,f'{r.model-r.diagonal:+.6f}',f'{r.model-r.unbounded:+.6f}',f'{own:.6f}')
print('PASS K587 decision and prior support counts')
