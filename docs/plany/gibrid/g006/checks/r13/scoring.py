"""Independent exact early scoring; never modifies frozen actions."""
from collections import defaultdict,Counter
from fractions import Fraction as Q
import math
from exact import atom,join,loss
from model import RULES,PAIRS,NAMES

def assess(rows,external):
 scored=[r for r in rows if r['status']=='ok'];counts=Counter(r['ticker'] for r in scored)
 if set(counts)!=set(NAMES):raise ValueError('empty evaluated ticker')
 bydate=defaultdict(list)
 for r in scored:
  r['weight']=Q(1,17*counts[r['ticker']]);bydate[r['tp']].append(r)
 risks={};parts={};ledger=[];dates=[];marks={}
 for rule in RULES:
  named={i:[[],[],[]] for i in NAMES}
  for tp,group in bydate.items():
   mass=sum(r['weight'] for r in group);bar=sum(r['weight']*r['Y']/r['levels'][rule] for r in group)/mass
   for r in group:
    w=r['weight'];z=r['Y']/r['levels'][rule]
    for j,e in enumerate((loss(z),loss(bar),loss(z/bar))):named[r['ticker']][j].append(e.scale(w))
  named={i:[join(v) for v in x] for i,x in named.items()};agg=[join(named[i][j] for i in NAMES) for j in range(3)]
  assert (agg[0]-agg[1]-agg[2]).bound()[0]<=0<=(agg[0]-agg[1]-agg[2]).bound()[1]
  risks[rule]=agg;parts[rule]=named
  ledger.append(dict(kind='loss',rule=rule,ticker='',m17=agg[0].val(),day=agg[1].val(),within=agg[2].val(),attempts=1,status='ok'))
 for F,G in PAIRS:
  rule=F+'/'+G;detail=defaultdict(list);quarter=defaultdict(list);dated=defaultdict(list);changed=Counter();gain=defaultdict(list);harm=defaultdict(list);d0=defaultdict(list);res=defaultdict(list)
  for r in scored:
   i=r['ticker'];f,g=r['levels'][F],r['levels'][G];w=r['weight'];y=r['Y'];a=1/g-1/f
   d=atom(y*a,g/f);detail[i].append(d.scale(w));dated[r['tp']].append(d.scale(w));quarter[i,r['date'].to_period('Q')].append((r,a,g/f))
   if f!=g:changed[i]+=1
   s=d.sign()
   if s>0:gain[i].append(d.scale(w))
   if s<0:harm[i].append(d.scale(-w))
   if f==g:d0[i].append(atom());res[i].append(Q(0))
   else:
    assert r['mu0'] is not None
    d0[i].append(atom(r['mu0']*a,g/f).scale(w));res[i].append(w*(y-r['mu0'])*a)
  pp=defaultdict(list);jj=defaultdict(Q)
  for (i,q),group in quarter.items():
   n=len(group);my=sum(r['Y'] for r,a,b in group)/n;ma=sum(a for r,a,b in group)/n
   w=group[0][0]['weight'];pp[i].append(join(atom(my*a,b).scale(w) for r,a,b in group))
   jj[i]+=w*(sum(r['Y']*a for r,a,b in group)-n*my*ma)
  per={i:join(detail[i]) for i in NAMES};perP={i:join(pp[i]) for i in NAMES};perJ=dict(jj)
  def combine(names):
   return dict(m17=join(per[i] for i in names),day=join(parts[G][i][1]-parts[F][i][1] for i in names),within=join(parts[G][i][2]-parts[F][i][2] for i in names),P=join(perP[i] for i in names),J=atom(sum(perJ[i] for i in names)),D0=join(join(d0[i]) for i in names),residual=atom(sum(sum(res[i]) for i in names)),gain=join(join(gain[i]) for i in names),harm=join(join(harm[i]) for i in names))
  allv=combine(NAMES);assert (allv['m17']-allv['P']-allv['J']).bound()[0]<=0<=(allv['m17']-allv['P']-allv['J']).bound()[1]
  dt={tp:join(v) for tp,v in dated.items()};absolute=[abs(v.val()) for v in dt.values()];con=max(absolute)/math.fsum(absolute) if math.fsum(absolute) else None
  eligible={r['ticker'] for r in scored if r['eligible']} if rule=='C/TC' else set(NAMES)
  wins={i for i in NAMES if changed[i] and i in eligible and per[i].sign()>0};changednames={i for i in NAMES if changed[i] and i in eligible}
  ev=join(per[i] for i in eligible)
  marks[rule]=dict(changed=len(changednames),wins=len(wins),D=allv['m17'].sign(),J=allv['J'].sign(),within=allv['within'].sign(),eligible=ev.sign(),available=bool(changednames))
  def emit(kind,name,vals):
   ledger.append(dict(kind=kind,rule=rule,ticker=name,**{k:v.val() for k,v in vals.items()},**{'sign_'+k:v.sign() for k,v in vals.items()},attempts=0,changed=(int(changed[name]>0) if name else len(changednames)),changed_rows=(changed[name] if name else sum(changed.values())),wins=int(name in wins) if name else len(wins),eligible=int(name in eligible) if name else len(eligible),eligible_gain=per[name].val() if name and name in eligible else (0. if name else ev.val()),concentration=con if not name else None,status='ok' if (changed[name] if name else changednames) else 'unavailable'))
  emit('contrast','',allv)
  if external:
   for i in NAMES:emit('name',i,combine([i]))
  for tp,d in dt.items():dates.append(dict(rule=rule,tp=tp,gain=d.val(),sign=d.sign()))
 return ledger,dates,marks


def decisions(marks):
 out=[]
 mechanisms={'A':['A/U','A/TA'],'B':['B/A','B/TB'],'C':['C/B','C/TC','C/A']}
 for branch,year,nquarter,need in [('E2016',2016,4,3),('E2018',2018,12,9)]:
  for hyp,contrasts in mechanisms.items():
   available=passed=0
   for block,mm in marks[branch].items():
    if block==str(year):continue
    av=all(mm[c]['available'] for c in contrasts)
    good=av and all(mm[c]['D']>0 and mm[c]['J']>0 for c in contrasts)
    if hyp=='C':good &= mm['C/TC']['eligible']>0
    available+=av;passed+=good
   ext=marks[branch][str(year)];extavailable=all(ext[c]['available'] for c in contrasts)
   support=all(ext[c]['changed']>=9 for c in contrasts)
   numerical=all(ext[c]['D']>0 and ext[c]['J']>0 and ext[c]['within']>0 and ext[c]['wins']>=9 for c in contrasts)
   if hyp=='C':numerical &= ext['C/TC']['eligible']>0
   accept=available>=need and passed>=need and extavailable and support and numerical
   status='pass' if accept else ('not_identified' if available<need else ('unavailable' if not extavailable else ('insufficient_support' if not support else 'numerical_fail')))
   out.append(dict(branch=branch,h=22,hyp=hyp,quarters=nquarter,available=available,passed=passed,required=need,external_available=extavailable,external_support=support,external_numerical=numerical,accept=accept,status=status))
 return out
