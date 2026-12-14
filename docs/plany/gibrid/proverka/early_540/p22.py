from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
def read(directory,table):
    x=pd.read_csv(directory/(table+'.csv')).query('h==5 and k==22')
    return x.set_index(['branch','block'] if table=='validation' else 'branch')
v=read(p,'validation')
v['k539']=read(p.parent/'early_539','validation').model
u=read(p,'support')
u['brier539']=read(p.parent/'early_539','transitions').brier
for b,year in [('full','2016'),('T2019','2018')]:
    target=v.loc[b,year]
    print(year,'C I 539 S 540',target.control,target.diagonal,target.k539,u.loc[b,'loss_s'],target.model)
    print('Brier q 539 S 540',*u.loc[b,['brier0','brier539','brier_s','brier']])
    inside=v.loc[b].drop(year)
    win=inside.model<inside[['control','diagonal','k539']].min(axis=1)
    print('wins',win.sum(),'of',len(win),inside.index[win].tolist())
