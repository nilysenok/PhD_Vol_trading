from claims792 import *
for r in s[(s.block=='2018')&(s.channel=='S')].itertuples():
 q=F(int(r.gap_num)*int(r.den),int(r.gap_den)*int(r.num))
 print(r.h,q,float(q))
for b in ['2016','2018']:
 print(b,d[(d.block==b)&(d.h==22)&(d.strict==0)].ticker.tolist())
print(s.groupby('h').certified.max().to_dict())
assert (d.strict==d.possible).all() and (s.strict==s.possible).all()
