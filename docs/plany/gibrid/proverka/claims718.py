from review718 import *
text=(P/'deep_718/ANALIZ.md').read_bytes()
print(hashlib.sha256(text).hexdigest())
x=T.set_index(['block','h','channel']);n=0
for line in text.decode().split('```')[1].strip().splitlines()[1:]:
 a=line.split()
 if len(a)==4:ch=a.pop(0)
 b,d,e=a
 row=x.loc[b,22,ch]
 def fmt(v):return f'{v:+.6f}'.replace('.',',').replace('-','−')
 assert d==fmt(row.d)+f'({int(row.dpositive)})' and e==fmt(row.e),(line,row)
 n+=1
assert n==9
ext=['2016','2018']
for h,ch,expected in [(1,'S',[1,1]),(5,'S',[1,1]),(1,'V',[1,1]),(5,'V',[1,-1]),(1,'A',[-1,-1]),(5,'A',[-1,-1])]:
 assert [x.loc[b,h,ch].dpasses for b in ext]==expected
assert x.loc['2017',1,'A'].dpositive==17
a=R[(R.h==22)&(R.channel=='A')].set_index(['block','ticker'])
for b,d,base,n,ov in [('2016',.01009,1264,2080,1288),('2018',-.00175,1520,2720,1721)]:
 print(b,a.loc[b,'IRAO'].d,a.loc[b,'LKOH'].d)
 assert a.loc[b,'LKOH'].d>0 and round(a.loc[b,'IRAO'].d,5)==d
 w=R[(R.h==22)&(R.channel=='V')&(R.block==b)]
 tab=np.asarray([[w[f'x{j}c{k}'].sum() for k in (1,2,3)] for j in range(3)])
 print(tab)
 assert tab[:,0].sum()==base and tab.sum()==n
 assert M[(M.block==b)&(M.h==22)].f7.sum()==ov and M[M.block==b].unknown.sum()==0
assert M[(M.block=='2015')&(M.h==22)].unknown.sum()==544
support=load(D/'support718.csv')
assert (support[(support.block=='2015Q2')&(support.h==22)&(support.channel=='V')].c2==2).all()
assert load(D/'gate718.csv').passed.sum()==18
assert round(.01-log1p(.01),5)==.00005
print('CLAIMS PASS')
