from run726 import *
frozen('FREEZE726.txt')
m=load(D/'summary726.csv')
z=m[(m.ticker!='ALL') & (m.block.str.len()==4)].copy()
g=load(D/'groups726.csv')
E=theta()[0]['H']
for (b,h),t in z.groupby(['block','h']):
 print(b,h,int((np.sign(t.d0)!=np.sign(t.d2)).sum()),int((t.H>E+1.e-10).sum()),t.loc[t.H.idxmin(),['ticker','H']].tolist(),t.loc[t.H.idxmax(),['ticker','H']].tolist())
for (b,a),t in g[(g.h==22)&(g.n>=2)].groupby(['block','axis']):print(b,a,len(t),int((t.H>E+1.e-10).sum()))
print('PASS')
