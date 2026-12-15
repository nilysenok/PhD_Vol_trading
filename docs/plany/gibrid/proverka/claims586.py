"""K589 claim check after independent early results were saved."""
import decision586 as d
import re
def reduced():
 text=(d.p.parent/'early_586/DECISION.md').read_text()
 lines=re.findall(r'^    P(5|22|63)\s+([+−][0-9,]+)\s+([+−][0-9,]+)\s+([+−][0-9,]+)$',text,re.M)
 assert len(lines)==6
 for j,(k,*values) in enumerate(lines):
    block=('2016','2018')[j//3];v=d.v
    r=v[(v.h==22)&(v.k==int(k))&v.block.eq(block)]
    assert len(r)==1
    assert [f'{(r.model-r[t]).item():+.6f}'.replace('-','−').replace('.',',') for t in ('diagonal','unbounded','v0')]==values
 row=d.ad[d.ad.h.eq(22)&d.ad.k.eq(5)].iloc[0]
 assert (row.full_positive,row.T2019_positive)==(12,10)
 r=v[v.h.isin([5,22])&v.k.isin([22,63])&v.block.isin(['2016','2018'])]
 assert len(r)==8 and (r.model>r.diagonal).all()
 print('PASS 18 annual DECISION deltas; positive slopes and h5/h22 T controls')
if __name__=='__main__':reduced()
