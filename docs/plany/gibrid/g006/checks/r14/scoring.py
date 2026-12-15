"""Independent exact early metrics and support, fixed forecast records only."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
import math
from kernel import ex,NAMES,MODELS,RULES,PAIRS

def assess(rows,external):
 scored=[r for r in rows if r['status']=='ok'];cnt=Counter(r['ticker'] for r in scored)
 if set(cnt)!=set(NAMES):raise ArithmeticError('NA block: missing evaluated name; preserve before scoring')
 bydate=defaultdict(list)
 for r in scored:r['w']=Q(1,17*cnt[r['ticker']]);bydate[r['tp']].append(r)
 metrics={};named={};ledger=[];contributions=[];marks={}
 for rule in RULES:
  per={i:[[],[],[],Q(),Q(),Q()] for i in NAMES}
  for tp,group in bydate.items():
   mass=sum((r['w'] for r in group),Q());bar=sum((r['w']*r['Y']/r['levels'][rule] for r in group),Q())/mass
   for r in group:
    w,y,f=r['w'],r['Y'],r['levels'][rule];z=y/f;i=r['ticker']
    for k,item in enumerate((ex.loss(z),ex.loss(bar),ex.loss(z/bar))):per[i][k].append(item.scale(w))
    per[i][3]+=w*(y-f)**2;per[i][4]+=w*abs(y-f)
    mu=r['mu'].get(rule[1:] if rule.startswith('L') else rule,f)
    per[i][5]+=w*(y-mu)**2
  per={i:[*[ex.join(v) for v in x[:3]],*x[3:]] for i,x in per.items()}
  agg=[*[ex.join(per[i][k] for i in NAMES) for k in range(3)],*[sum((per[i][k] for i in NAMES),Q()) for k in range(3,6)]]
  # Algebraic identity checked as interval containment; strict tests use exact expressions.
  lo,hi=(agg[0]-agg[1]-agg[2]).bound();assert lo<=0<=hi
  metrics[rule]=agg;named[rule]=per
  ledger.append(dict(kind='loss',rule=rule,ticker='ALL',m17=agg[0].val(),day=agg[1].val(),within=agg[2].val(),mse=float(agg[3]),mae=float(agg[4]),mse_mu=float(agg[5]),attempts=1,status='ok'))
 for F,G in PAIRS:
  contrast=F+'/'+G;k=int((F[2:] if F.startswith('LP') else F[1:]) if F.startswith(('P','LP')) else G[-1]);iscont=F.startswith('L')
  eligible={};perD=defaultdict(list);dt=defaultdict(list);qq=defaultdict(list);gains=[];harms=[];changed=Counter();egain=defaultdict(list);erows=Counter();flips=Counter();totalrows=Counter()
  for r in scored:
   i,w,y=r['ticker'],r['w'],r['Y'];f,g=r['levels'][F],r['levels'][G];a=1/g-1/f;d=ex.atom(y*a,g/f);change=f!=g
   perD[i].append(d.scale(w));dt[r['tp']].append(d.scale(w));qq[i,r['date'][:7] if False else r['quarter']].append((r,a,g/f))
   changed[i]+=change;totalrows[i]+=1
   sign=d.sign()
   if sign>0:gains.append(d.scale(w))
   if sign<0:harms.append(d.scale(-w))
   support=r['active'] and change and r['variation']['z',k-1,r['g']]
   if G.startswith(('T','LT')):support &= r['variation']['t',k-1,r['g']]
   if support:erows[i]+=1;egain[i].append(d.scale(w))
  per={i:ex.join(perD[i]) for i in NAMES};perP=defaultdict(list);perJ=defaultdict(Q)
  for (i,q),group in qq.items():
   n=len(group);my=sum((r['Y'] for r,a,b in group),Q())/n;ma=sum((a for r,a,b in group),Q())/n;w=group[0][0]['w']
   perP[i].append(ex.join(ex.atom(my*a,b).scale(w) for r,a,b in group));perJ[i]+=w*(sum((r['Y']*a for r,a,b in group),Q())-n*my*ma)
  D=ex.join(per.values());PP=ex.join(ex.join(perP[i]) for i in NAMES);JJ=sum(perJ.values(),Q());within=metrics[G][2]-metrics[F][2];msegain=metrics[G][5]-metrics[F][5]
  lo,hi=(D-PP-ex.atom(JJ)).bound();assert lo<=0<=hi
  E=ex.join(ex.join(v) for v in egain.values());ed=E.sign();cn=sum(bool(erows[i]) for i in NAMES);wins=sum(erows[i]>0 and per[i].sign()>0 for i in NAMES)
  represented=True
  if k==2:
   for typ in ('z','t'):
    represented &= {r[typ][1] for r in scored if r['active']}=={0,1}
  available=bool(sum(erows.values())) and represented
  good=D.sign()>0 and JJ>0 and msegain>0 and ed>0
  status='unavailable' if not available else 'insufficient_support' if external and cn<9 else 'pass' if good and (not external or within.sign()>0 and wins>=9) else 'fail'
  if not iscont:marks[contrast]=dict(status=status,D=D.sign(),J=int(JJ>0)-int(JJ<0),mse=int(msegain>0)-int(msegain<0),within=within.sign(),eligible=ed,eligible_names=cn,wins=wins)
  dated={d:ex.join(v) for d,v in dt.items()};ds={d:v.val() for d,v in dated.items()};den=math.fsum(abs(v) for v in ds.values());con=max(map(abs,ds.values()))/den if den else None
  removed=min(ds,key=lambda d:(-abs(ds[d]),d));without=D-dated[removed]
  ledger.append(dict(kind='contrast',rule=contrast,ticker='ALL',m17=D.val(),day=(metrics[G][1]-metrics[F][1]).val(),within=within.val(),mse=float(metrics[G][3]-metrics[F][3]),mae=float(metrics[G][4]-metrics[F][4]),mse_mu=float(msegain),J=float(JJ),P=PP.val(),eligible_gain=E.val(),eligible_rows=sum(erows.values()),eligible_names=cn,wins=wins,changed_rows=sum(changed.values()),concentration=con,gain=ex.join(gains).val(),harm=ex.join(harms).val(),without_date=removed,without_gain=without.val(),attempts=0,status=status))
  if external:
   for i in NAMES:
    ledger.append(dict(kind='name',rule=contrast,ticker=i,m17=per[i].val(),day=(named[G][i][1]-named[F][i][1]).val(),within=(named[G][i][2]-named[F][i][2]).val(),mse=float(named[G][i][3]-named[F][i][3]),mae=float(named[G][i][4]-named[F][i][4]),mse_mu=float(named[G][i][5]-named[F][i][5]),J=float(perJ[i]),P=ex.join(perP[i]).val(),eligible_gain=ex.join(egain[i]).val(),eligible_rows=erows[i],eligible_names=int(erows[i]>0),wins=int(erows[i]>0 and per[i].sign()>0),changed_rows=changed[i],attempts=0,status='ok' if erows[i] else 'unavailable'))
  for day,value in dated.items():contributions.append(dict(rule=contrast,tp=day,gain=value.val(),sign=value.sign()))
 return ledger,contributions,marks

def decisions(marks):
 out=[]
 for branch,year,need in [('E2016',2016,3),('E2018',2018,9)]:
  for k in (1,2,3):
   contrasts=[f'P{k}/W',f'P{k}/T{k}',f'H/H{k}'];b=marks[branch]
   success=available=0
   for block,v in b.items():
    if block==str(year):continue
    states=[v[c]['status'] for c in contrasts];success+=all(x=='pass' for x in states);available+=all(x in ('pass','fail') for x in states)
   ext=[b[str(year)][c]['status'] for c in contrasts]
   status='unavailable' if 'unavailable' in ext else 'insufficient_support' if 'insufficient_support' in ext or available<need else 'fail' if 'fail' in ext or success<need else 'pass'
   out.append(dict(branch=branch,k=k,available=available,passed=success,required=need,status=status,accept=status=='pass'))
 return out
