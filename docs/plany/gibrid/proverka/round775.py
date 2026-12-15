from run775 import *
seal('FREEZE775.txt')
a=load('counts775.csv')
print(a.query("block=='2016' and h==22 and side=='old' and ticker in ['LKOH','SBER','TATN']").to_string(index=False))
for key,t in a.query("side=='new' and block in ['2016','2018']").groupby(['block','h']):
 print(key,100*t.t.sum()/t.r.sum(),t.t.sum())
 if key[1]==22:
  print(100*t[['t0','t1','t2','t6']].sum()/t.t.sum())
  print(t.nlargest(2,'t')[['ticker','t','t0','t1']].to_string(index=False,float_format=lambda x:f"{x:.12f}"))
