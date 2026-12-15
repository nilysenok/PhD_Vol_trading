"""Independent K593 conjunction of all prespecified early criteria."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka';OUT=P/'early_590_checked';KEY=['branch','block','h','k']
def read(n,name='validation'):
 folder=OUT if n==590 else P/f'early_{n}'
 if n==588:folder=P/'early_588_repeat'
 return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')
def run():
 v=read(590).set_index(KEY);t=read(590,'transfer').set_index(KEY);d=read(590,'diagnostics');parts=read(590,'decomposition').set_index(['branch','h','rule']);support=read(590,'support')
 wins=v.model.lt(v.control)&v.model.lt(v.v0)&v.model.lt(v.diagonal)&v.model.lt(v.unbounded)&v.model.lt(read(587).set_index(KEY).model)
 wins &= t.new5.lt(t.a5)&t.p5.lt(t.t5)&t.new22.lt(t.a22)&t.p22.lt(t.t22)&t.worst.lt(0)
 for n in (588,589):
  old=read(n).set_index(KEY);old_t=read(n,'transfer').set_index(KEY);wins &= v.model.lt(old.model)&t.new5.lt(old_t.new5)&t.new22.lt(old_t.new22)
 ctrl=read(590,'controls');ctrl.anchor=ctrl.anchor.str.replace('A','',regex=False).astype(int);ctrl=ctrl.set_index(KEY+['method','anchor']).loss
 for anchor in (5,22):wins &= ctrl.xs(('WE',anchor),level=['method','anchor']).lt(ctrl.xs(('W',anchor),level=['method','anchor']))
 out=[]
 for h in (1,5,22):
  for k in (5,22,63):
   row=dict(h=h,k=k,passed=True)
   for branch,year,needed in [('full','2016',3),('T2019','2018',9)]:
    win=wins.xs((branch,h,k),level=['branch','h','k']);diag=d[d.branch.eq(branch)&d.h.eq(h)&d.k.eq(k)];s=support[support.branch.eq(branch)&support.h.eq(h)&support.k.eq(k)]
    quarters=int(win[win.index.str.contains('Q')].sum());pers=parts.loc[branch,h,f'P{k}'].personal<parts.loc[branch,h,'I'].personal
    positive=int(diag.sign.gt(0).sum());changed=int(diag.changed_v.gt(0).sum());active=int(s.changed_r.gt(0).sum())
    row.update({branch+'_'+name:value for name,value in dict(annual=bool(win.loc[year]),quarters=quarters,personal=pers,positive=positive,changed_v=changed,active_m=active).items()});row['passed'] &= bool(win.loc[year] and quarters>=needed and pers and positive>=9 and changed>=9 and active>=9)
   out.append(row)
 result=pd.DataFrame(out);result.to_csv(P/'ADMISSION_590.csv',index=False);print(result.to_string(index=False));assert not result.passed.any();print('PASS independent criteria0/9')
if __name__=='__main__':run()
