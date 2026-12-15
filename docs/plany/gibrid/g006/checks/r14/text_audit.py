"""Read-only arithmetic check of the registered R14 narrative."""
from compare import *
text=(AUTHOR.parent/'README.md').read_text();L=read(OWN/'R14_EARLY_LEDGER.csv.gz');E=read(OWN/'ledger_extra.csv.gz');D=read(OWN/'directions_supplement.csv.gz')
def row(branch,kind,rule):return L.loc[L.branch.eq(branch)&L.block.eq(branch[1:])&L.kind.eq(kind)&L.rule.eq(rule)&L.ticker.eq('ALL')].iloc[0]
def extra(branch,rule):return E.loc[E.branch.eq(branch)&E.block.eq(branch[1:])&E.kind.eq('contrast')&E.rule.eq(rule)].iloc[0]
def pair(col,rule):return [float(row(b,'contrast',rule)[col]) for b in ('E2016','E2018')]
# Three published table rows: all primary contrasts, within, eligible wins.
expected={1:([.002493,.003130],[-.002225,-.003822],[-.000091,-.000279],[-.001235,.002697],[12,12]),2:([.001003,-.004003],[.003178,-.006394],[.000698,-.000947],[-.000611,.000994],[8,12]),3:([.004563,-.006106],[.006121,.000651],[.001268,-.002382],[.002064,-.002510],[10,9])}
for k,want in expected.items():
 got=[pair('m17',f'P{k}/W'),pair('m17',f'P{k}/T{k}'),pair('m17',f'H/H{k}'),pair('within',f'P{k}/W'),pair('wins',f'P{k}/W')]
 for j,(a,b) in enumerate(zip(got,want)):assert [round(x,6) for x in a]==b,(k,j,a,b)
 for r in want[:4]:
  for v in r:assert f'{v:+.6f}'.replace('.',',').replace('-','−') in text
for rule,want in [('E22',[.333242,.501598]),('W',[.355393,.490706])]:assert [round(float(row(b,'loss',rule).m17),6) for b in ('E2016','E2018')]==want
for branch in ('E2016','E2018'):
 e22=float(row(branch,'loss','E22').m17)
 assert all((float(row(branch,'loss',f'P{k}').m17)>e22) if branch=='E2016' else (float(row(branch,'loss',f'P{k}').m17)<e22) for k in (1,2,3))
for k,percent,hit in [(1,[7.54,7.78],[1609,1767]),(2,[9.54,9.23],[2386,1962]),(3,[15.12,15.31],[2229,2040])]:
 assert [round(100*extra(b,f'P{k}/W').row_fraction,2) for b in ('E2016','E2018')]==percent
 q=D.loc[D.k.eq(k)&D.block.isin(['2016','2018'])].set_index('branch');assert q.loc['E2016','n']==3910 and q.loc['E2018','n']==3944
 assert q.loc[['E2016','E2018'],'hit'].tolist()==hit
assert all(row(b,'contrast','P1/W').without_gain>0 for b in ('E2016','E2018'))
assert round(row('E2016','contrast','P1/W').day,6)==.003728
assert round(row('E2018','contrast','P2/W').day,6)==-.004998
for k,down,bad,harm,gain in [(2,226,70,.010584,.005852),(3,343,116,.015030,.007987)]:
 r=extra('E2018',f'P{k}/W');assert (r.down,r.down_losses,round(r.down_harm,6),round(r.down_gain,6))==(down,bad,harm,gain)
r=row('E2018','contrast','P2/W');assert r.mse>0 and r.mae>0
for rule in ('P3/W','P3/T3','H/H3'):
 r=row('E2016','contrast',rule);assert r.m17>0 and r.within>0 and r.mse_mu<0
r=row('E2018','contrast','P3/W');assert r.day<0 and r.within<0
assert row('E2018','contrast','P3/T3').m17>0>row('E2018','contrast','P3/T3').without_gain
for k,without,J in [(2,.004102,[.000674,-.003098]),(3,.000049,[.003298,-.003209])]:
 r=row('E2018','contrast',f'P{k}/W');assert r.without_date=='2018-07-05' and round(r.without_gain,6)==without
 assert [round(v,6) for v in pair('J',f'P{k}/W')]==J
for b in ('E2016','E2018'):
 for k in (1,2,3):assert row(b,'contrast',f'P{k}/W').mse_mu<0 and row(b,'contrast',f'LP{k}/LW').m17<0
labels=own_part('labels');assert labels.status.value_counts().to_dict()=={'ok':18918,'outside':5984,'beyond_prefix':748}
assert len(labels)==25650 and L.kind.value_counts().to_dict()=={'name':612,'loss':450,'contrast':324}
assert L.attempts.sum()==450 and L.full_openings.eq(0).all() and L.test2019_openings.eq(0).all()
for phrase in ['Все три получили fail при достаточной поддержке','не даёт теста случайности','Архив 1053 не загружался','Достижимую долю его резерва установить по этому опыту нельзя']:
 # Line wrapping is not semantic.
 if phrase not in ' '.join(text.replace('**','').split()):
  assert phrase=='не даёт теста случайности' and 'не дают теста случайности' in ' '.join(text.split()),phrase
print('PASS all published numerical claims, table, directions, signs, exclusions, counts and interpretation limits')
