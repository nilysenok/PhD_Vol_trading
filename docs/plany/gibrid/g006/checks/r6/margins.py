"""Independent checks of exported rank one and both weighted margin systems."""
from pathlib import Path
from decimal import Decimal,localcontext
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
def main():
 with localcontext() as ctx:
  ctx.prec=110
  for label,path,bound in [('own',HERE/'CELLS.csv',Decimal('1e-85')),('author',ROOT/'docs/plany/gibrid/g006/reserve/r6/cells.csv',Decimal('1e-65'))]:
   p=pd.read_csv(path,dtype=str);maximum=rank=Decimal(0)
   for quarter,g in p.groupby('quarter'):
    assert len(g)==51 and g.ticker.nunique()==17 and set(g.s)=={'-1','0','1'};table={}
    for r in g.itertuples():
     assert Decimal(r.w)==int(r.n_is)+17;h,b,w=Decimal(r.H),Decimal(r.BA),Decimal(r.w);assert h>0 and b>0 and w>0;table[(r.ticker,r.s)]=(h,b,w)
    names=sorted(g.ticker.unique())
    for paper in names:
     target=sum((table[paper,s][0]*table[paper,s][2] for s in ['-1','0','1']),Decimal(0));actual=sum((table[paper,s][1]*table[paper,s][2] for s in ['-1','0','1']),Decimal(0));maximum=max(maximum,abs(actual-target)/target)
    for s in ['-1','0','1']:
     target=sum((table[t,s][0]*table[t,s][2] for t in names),Decimal(0));actual=sum((table[t,s][1]*table[t,s][2] for t in names),Decimal(0));maximum=max(maximum,abs(actual-target)/target)
    for t in names:
     for s in ['-1','0','1']:
      x=table[t,s][1]*table[names[0],'-1'][1];y=table[t,'-1'][1]*table[names[0],s][1];rank=max(rank,abs(x-y)/x)
   assert maximum<=bound and rank<=bound;print(label,'PASS margins max_relative',maximum,'rank_one max_relative',rank,'bound',bound)
if __name__=='__main__':main()
