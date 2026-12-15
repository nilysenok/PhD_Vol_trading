"""Independent read-only R15A README arithmetic, no new forecasts or splits."""
from compare import *
def main():
 text=(AUTHOR.parent/'README.md').read_text();norm=' '.join(text.replace('**','').split());L=read(OWN/'R15A_EARLY_LEDGER.csv.gz');E=read(OWN/'ledger_extra.csv.gz');S=own_part('support');V=read(OWN/'verdict.csv.gz')
 def row(branch,kind,rule):return L[L.branch.eq(branch)&L.block.eq(branch[1:])&L.kind.eq(kind)&L.rule.eq(rule)&L.ticker.eq('ALL')].iloc[0]
 def values(field,rule):return [float(row(branch,'contrast',rule)[field]) for branch in ('E2016','E2018')]
 def extras(branch,rule):return E[E.branch.eq(branch)&E.block.eq(branch[1:])&E.kind.eq('contrast')&E.rule.eq(rule)].iloc[0]
 def rounded(x,want,digits=6):assert round(float(x),digits)==want,(x,want)
 def claim(x,literal):
  digits=len(literal.split('.')[1]);assert f'{float(x):.{digits}f}'==literal,(x,literal)
  assert literal.replace('.',',').replace('-','−') in text,literal
 for rule,want in {'E5':[.418687,.678009],'E22':[.333242,.501598],'E63':[.319250,.470467],'W':[.355393,.490706],'L':[.334830,.468755],'R':[.352606,.528488],'A':[.348849,.476960],'H':[.341430,.465209]}.items():
  assert [round(float(row(b,'loss',rule).m17),6) for b in ('E2016','E2018')]==want
  assert all(f'{x:.6f}'.replace('.',',') in text for x in want)
 table={'L/W':([.020563,.021951],[.012461,-.003059],[.008399,.014020],[9,11]),'A/R':([.003757,.051528],[.007813,.045673],[-.001175,.000362],[9,9]),'R/W':([.002786,-.037782],[-.002040,-.047826],[.003281,.005692],[7,7]),'A/L':([-.014019,-.008206],[-.006688,.000906],[-.006293,-.007966],[7,6]),'A/W':([.006543,.013746],[.005774,-.002153],[.002106,.006054],[7,7]),'A/H':([-.007420,-.011752],[.003275,-.000544],[-.008749,-.009948],[10,6])}
 for rule,expected in table.items():
  for field,want in zip(('m17','J','within','wins'),expected):assert [round(x,6) for x in values(field,rule)]==want
  assert all(extras(b,rule).changed==17 for b in ('E2016','E2018'))
 for b,y in [('E2016','2016'),('E2018','2018')]:
  p=L[L.branch.eq(b)&L.block.eq(y)&L.kind.eq('contrast')&~L.rule.str.startswith('C')]
  assert p[p.status=='pass'].rule.tolist()==(['L/W'] if y=='2016' else ['A/R'])
 assert V.status.eq('fail').all();assert V[V.branch=='E2016'].wins.tolist()==[0,0,0];assert V[V.branch=='E2018'].wins.tolist()==[3,2,2]
 for b,pct,up,bad,gain,harm,rank,without,cont in [('E2016',15.12,320,203,.027151,.006993,.014812,.017727,.024877),('E2018',25.03,511,313,.033879,.013905,.013232,.017186,.038639)]:
  q=extras(b,'L/W');rounded(q.mass*100,pct,2);assert (q.up,q.up_losses)==(up,bad);rounded(q.up_gain,gain);rounded(q.up_harm,harm);rounded(row(b,'contrast','L/W').rank2_gain,rank);rounded(row(b,'contrast','L/W').without_gain,without);rounded(row(b,'contrast','CL/CW').m17,cont)
  q=row(b,'contrast','L/W');assert q.rmse>0 and q.mae>0 and q.mse_mu>0
 claim(row('E2018','contrast','L/W').P,'0.025010');claim(row('E2018','contrast','L/W').J,'-0.003059')
 q=row('E2018','contrast','R/W');assert q.without_date=='2018-04-09';claim(q.without_gain,'0.010336');claim(q.rank2_gain,'-0.045794');assert q.within>0
 q=extras('E2018','R/W');assert (q.down,q.down_losses)==(591,175);claim(q.down_harm,'0.076262');claim(q.down_gain,'0.016652')
 for b,value in [('E2016',-.012538),('E2018',-.003328)]:
  q=row(b,'contrast','A/L');assert q.m17<0 and q.within<0;rounded(q.without_gain,value)
 for b in ('E2016','E2018'):
  assert row(b,'contrast','A/W').m17>0 and row(b,'contrast','A/H').m17<0 and row(b,'contrast','A/L').m17<0
 q=row('E2018','contrast','A/R');assert q.without_date=='2018-04-09';claim(q.without_gain,'0.002178')
 q=row('E2016','contrast','A/R');assert q.within<0 and q.mse_mu<0
 q=row('E2018','contrast','CA/CH');claim(q.m17,'0.003881');claim(q.without_gain,'-0.005819')
 def support(b,r):return S[S.branch.eq(b)&S.block.eq(b[1:])&S.ticker.eq('VTBR')&S.rule.eq(r)].iloc[0]
 q=support('E2016','A');assert q.n==q.positive==309;rounded(q.max_share*100,25.32,2);rounded(q.ess,8.49,2);rounded(support('E2016','H').ess,42.13,2)
 q=support('E2018','R');assert q.n==813;rounded(q.ess,25.78,2);rounded(support('E2018','H').ess,91.28,2)
 assert all(row('E2016','loss','E63').m17<row('E2016','loss',r).m17 for r in MODELS)
 assert all(row('E2018','loss',r).m17<row('E2018','loss','E63').m17 for r in ('L','H'))
 labels=own_part('labels');assert labels.status.value_counts().to_dict()=={'ok':18918,'outside':5984,'prefix':748};assert len(labels)==25650
 assert L.kind.value_counts().to_dict()=={'name':408,'loss':234,'contrast':216};assert L.attempts.sum()==234 and L.full_openings.eq(0).all() and L.test2019_openings.eq(0).all()
 rounding=read(OWN/'author_rounding_checks.csv.gz');assert rounding.bound.sum()==127620 and rounding.fallback.sum()==630
 for phrase in ['Все три гипотезы получили fail при достаточной поддержке','Тест 2019, full и архив 1053 в опыт не входят','Его нельзя использовать как доступный на дату прогноза сигнал','Применимость к закрытым опорам не проверялась']:
  assert phrase in norm,phrase
 print('PASS all README quantitative claims, tables, signs, concentration/support, counts and interpretation limits')
if __name__=='__main__':main()
