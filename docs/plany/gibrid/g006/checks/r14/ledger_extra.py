"""Registered directional/gain/cost fields from own frozen levels, no new rule."""
from collections import defaultdict,Counter
from fractions import Fraction as Q
import math,pandas as pd
from kernel import ex,PAIRS,NAMES
from compare import HERE,OWN,AUTHOR,read,compare

def main():
 out=[];maxcert=[]
 for path in sorted(OWN.glob('E*_forecasts.csv.gz')):
  branch,block=path.name.split('_')[:2];stem=f'{branch}_{block}';key=['branch','block','h','ticker','date']
  f=read(path);lab=read(OWN/f'{stem}_labels.csv.gz');codes=read(OWN/f'{stem}_codes.csv.gz');rows=f.merge(lab,on=key,validate='one_to_one').merge(codes,on=key,validate='one_to_one',suffixes=('','_code'));rows=rows.loc[rows.status.eq('ok')];cnt=Counter(rows.ticker)
  for F,G in PAIRS:
   data=[];dates=defaultdict(list)
   cF=F[1:] if F.startswith('L') else F;cG=G[1:] if G.startswith('L') else G
   for row in rows.to_dict('records'):
    y,fv,gv=Q(float(row['rv'])),Q(float(row[F])),Q(float(row[G]));w=Q(1,17*cnt[row['ticker']]);expr=ex.atom(y*(1/gv-1/fv),gv/fv);sg=expr.sign();d=expr.val()
    v=dict(i=row['ticker'],date=row['tp'],w=w,changed=fv!=gv,codes=row[cF+'_code']!=row[cG+'_code'],up=fv>gv,down=fv<gv,sg=sg,expr=expr,d=d)
    data.append(v);dates[row['tp']].append(expr.scale(w))
   dt={d:ex.join(v) for d,v in dates.items()}
   # Exact comparison of absolute contributions; calendar order resolves exact ties.
   first=None;best=None
   for d in sorted(dt):
    z=dt[d];value=z.scale(z.sign())
    if best is None or (value-best).sign()>0:first,best=d,value
   maxcert.append(dict(branch=branch,block=block,h=22,rule=F+'/'+G,largest_tp=first,method='exact-directed-log-comparison'))
   groups=[('contrast','ALL',data)]
   if block in ('2016','2018'):groups += [('name',i,[r for r in data if r['i']==i]) for i in NAMES]
   for kind,name,group in groups:
    changed=[r for r in group if r['changed']];names={r['i'] for r in changed}
    result=dict(branch=branch,block=block,h=22,kind=kind,rule=F+'/'+G,ticker=name,changed_rows=len(changed),row_fraction=len(changed)/len(group),codes_changed=sum(r['codes'] for r in group),mass=float(sum((r['w'] for r in changed),Q())),changed=len(names),name_fraction=len(names)/17 if kind=='contrast' else None,gain=ex.join(r['expr'].scale(r['w']) for r in group if r['sg']>0).val(),harm=ex.join(r['expr'].scale(-r['w']) for r in group if r['sg']<0).val())
    for tag in ('up','down'):
     v=[r for r in group if r[tag]];result.update({tag:len(v),tag+'_losses':sum(r['sg']<0 for r in v),tag+'_ties':sum(r['sg']==0 for r in v),tag+'_harm':ex.join(r['expr'].scale(-r['w']) for r in v if r['sg']<0).val(),tag+'_gain':ex.join(r['expr'].scale(r['w']) for r in v if r['sg']>0).val()})
    out.append(result)
  print('EXTRA',stem,flush=True)
 a=pd.DataFrame(out);a.to_csv(OWN/'ledger_extra.csv.gz',index=False,float_format='%.17g',compression='gzip');mc=pd.DataFrame(maxcert);mc.to_csv(OWN/'date_max_cert.csv.gz',index=False,compression='gzip')
 b=read(AUTHOR/'R14_EARLY_LEDGER.csv.gz');b=b.loc[b.kind.isin(['name','contrast'])];key=['branch','block','h','kind','rule','ticker']
 cols=[c for c in a if c not in key];res=compare(a,b,key,cols)
 # This also independently certifies the max-date selected in the primary scalar run.
 own=read(OWN/'R14_EARLY_LEDGER.csv.gz');own=own.loc[own.kind.eq('contrast')].rename(columns={'without_date':'largest_tp'})
 compare(mc,own,['branch','block','h','rule'],['largest_tp'],True);compare(mc,b.loc[b.kind.eq('contrast')],['branch','block','h','rule'],['largest_tp'],True)
 pd.DataFrame(res).to_csv(HERE/'COMPARISON_EXTRA.csv.gz',index=False,compression='gzip');print('PASS all supplementary gain/harm/directions/counts/masses/namefields; exact date maximum',len(a),flush=True)
if __name__=='__main__':main()
