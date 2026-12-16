"""K828: outcome-aware diagnosis of fixed K827 forecasts; no tuning."""
from release824 import *
def run():
 card=repo/'docs/plany/gibrid/kartochki/K828_krug825.md'
 assert hashlib.sha256(card.read_bytes()).hexdigest() in (D/'FREEZE825_CODEX.txt').read_text()
 rows=[]
 ledger=load(D/'ledger824.csv').set_index(['branch','block','h','rule'])
 for meta,s,f,bet,pars,t,y,v in generate():
  if 'Q' in meta['block']:continue
  ok=y>0;w=np.broadcast_to(1/(17*ok.sum(0)),y.shape)
  for j,rule in enumerate(candidates,7):
   totals=np.zeros(3)
   for k,day in enumerate(s):
    m=ok[k];a=w[k,m];W=fsum(a)
    if not W:continue
    r=y[k,m]/f[k,m,4];z=y[k,m]/f[k,m,j]
    B=fsum(a*r);A=fsum(a*z)
    b=np.log(f[k,m,j]/f[k,m,4])
    profile=W*np.log(A/B)+fsum(a*b)
    scale=A-B-W*np.log(A/B)
    ordinary=fsum(a*(z-r+b))
    rp=r/(B/W);zp=z/(A/W)
    check=fsum(a*(zp-1-np.log(zp)-rp+1+np.log(rp)))
    direct=fsum(a*(z-1-np.log(z)-r+1+np.log(r)))
    assert abs(profile-check)<1e-11 and abs(ordinary-direct)<1e-11
    assert abs(profile+scale-ordinary)<1e-11
    totals+=np.array([profile,scale,ordinary])
    rows.append(dict(**meta,rule=rule,grouping='s',date=str(day),profile=profile,scale=scale,ordinary=ordinary))
   key=tuple(meta.values())
   assert abs(totals[-1]-ledger.at[(*key,rule),'loss']+ledger.at[(*key,'L_J'),'loss'])<1e-11
   totals=np.zeros(3)
   for day in np.unique(v[ok]):
    m=ok&(v==day);a=w[m];W=fsum(a)
    if not W:continue
    r=y[m]/f[:,:,4][m];z=y[m]/f[:,:,j][m]
    B=fsum(a*r);A=fsum(a*z)
    b=np.log(f[:,:,j][m]/f[:,:,4][m])
    profile=W*np.log(A/B)+fsum(a*b)
    scale=A-B-W*np.log(A/B)
    ordinary=fsum(a*(z-r+b))
    rp=r/(B/W);zp=z/(A/W)
    check=fsum(a*(zp-1-np.log(zp)-rp+1+np.log(rp)))
    direct=fsum(a*(z-1-np.log(z)-r+1+np.log(r)))
    assert abs(profile-check)<1e-11 and abs(ordinary-direct)<1e-11
    assert abs(profile+scale-ordinary)<1e-11
    totals+=np.array([profile,scale,ordinary])
    rows.append(dict(**meta,rule=rule,grouping='v',date=str(day),profile=profile,scale=scale,ordinary=ordinary))
   assert abs(totals[-1]-ledger.at[(*key,rule),'loss']+ledger.at[(*key,'L_J'),'loss'])<1e-11
 q=pd.DataFrame(rows)
 p=P/'deep_825';p.mkdir(exist_ok=True)
 q.to_csv(p/'days.csv',index=False)
 summary=[]
 for key,g in q.groupby(['branch','block','h','rule','grouping']):
  scale=abs(g.scale)
  summary.append(dict(zip(['branch','block','h','rule','grouping'],key),profile_better_fraction=float((g.profile<0).mean()),max_scale_abs_share=float(scale.max()/scale.sum()) if scale.sum() else 0.))
 pd.DataFrame(summary).to_csv(p/'concentration.csv',index=False)
 z=q.pivot(index=['branch','block','h','grouping','date'],columns='rule',values=['profile','scale','ordinary'])
 (z.xs('X',axis=1,level=1)-z.xs('Q',axis=1,level=1)).to_csv(p/'X_minus_Q.csv')
 (z.xs('S',axis=1,level=1)-z.xs('Q',axis=1,level=1)).to_csv(p/'S_minus_Q.csv')
 out=q.groupby(['branch','block','h','rule','grouping'])[['profile','scale','ordinary']].sum()
 out.to_csv(p/'totals.csv')
 (p/'ANALIZ.md').write_text('# Круг 825: разложение со знанием исхода\n\n'+
 'Положительное число означает ухудшение относительно L_J.\n'+
 'Обычная потеря = профиль + остаток масштаба. Диагностика на фактических метках, не прогноз.\n\n'+out.to_string()+'\n\n'+
 'Дневные тождества и суммы к ledger824 проверены до 1e-11 двумя алгебраическими способами.\n'+
 'Новых прогнозов, настройки и открытий full/2019 нет.\n')
 print(out.to_string());print('PASS',len(q),'diagnostic rows')
if __name__=='__main__':run()
