from compare582 import read,OUT,ROOT
text=(ROOT/'early_582/DECISION.md').read_text()
a=read(OUT/'validation.csv')
admission=read(ROOT/'proverka/ADMISSION_582.csv')
assert not admission.passed.any() and not admission.all_positive_gate.any()
assert admission.full_quarters.max()==0 and admission.T2019_quarters.max()==1
for row in read(OUT/'interaction.csv').itertuples():
 y=str(row.year)
 d=a.loc[a.h.eq(22)&a.block.eq(y)].sort_values('k')
 assert len(d)==3 and d.unbounded.nunique()==1 and d.diagonal.nunique()==1
 cells=[y]
 cells += [f'{v:+.6f}' for v in (d.model-d.unbounded).values]
 for value in cells: assert value.replace('.',',').replace('-','−') in text,value
 assert row.identity_max<1e-13
print('PASS K585 decision, early h22 coverage, comparison to U, overlap, no primary admission')
