from run785 import *
frozen('FREEZE785.txt')
a=load('detail785.csv')
for br,tab in a.groupby('branch',sort=False):
 print(br)
 for h in H:
  t=tab[(tab.h==h)&(tab.kind=='I')&~tab.block.str.contains('Q')].set_index('ticker')
  rms=lambda k:np.sqrt(t[k].sum()/t.n.sum())
  print(h,'%.6f %.6f %.5f %.5f %.5f'%(rms('R'),rms('Nnew'),rms('up'),rms('down'),rms('asym')),t.flip.sum(),t.n.sum(),t.flip.min(),t.flip.max(),t.R.idxmax(),(t.R<t.Nnew).sum(),rms('R')/rms('Nnew'),t.large.sum(),t.violation.sum())
 g=tab[(tab.h==22)&(tab.kind=='G')]
 print(g.groupby('block',sort=False).disc.sum().to_dict(),g.n.sum(),g.interact.sum(),g.disc.sum(),'%.5f'%np.sqrt(g.J.sum()/g.n.sum()))
print((a[a.kind=='I'].disc).sum())
