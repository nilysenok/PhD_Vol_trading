"""R21-II positive operation projection; no text/argument export."""
import re,hashlib
PATTERN=re.compile(r'(?<![\w.])(log1p|log|ln|exp|expm1|sqrt|abs|clip|min|max|mean|median|sum|quantile|sign|tanh|softmax|sigmoid|where|rank|std|var|cov|corr|prod|floor|ceil|round|I)[ \t]*\(')
DENY='метрик|факт|цель|эффект|значим|отклон|разниц|улучш|ухудш|прош|статист|превосх|ниже|выше|таблиц|итог|планк|запас|ошибк|отчёт|отчет|валидац|тест|выиг|loss|gain|score|bootstrap|p-value|holdout|оценоч|2017|2018|2020|2021|2023|2024|2025|2026|http|://'.split('|')
WORDS='формул|механизм|признак|гипотез|опор|вес|лаг|горизонт|при |если|иначе|прогноз|параметр|окн|масштаб|оценив|коэффиц|контрол|поправ|сигнал|данны|выбор|состав|холодн|истори|время|услови|порог|самос|регуляр|правил|алгоритм|=|∑|Σ|β|θ|√|×|результат|проигр|выигр|потер|qlike|rmse|mae|итог|открыт|full|2019|2022|допуск|проверк'.lower().split('|')
GROUPS=(set('log1p log ln exp expm1 sqrt abs tanh sigmoid'.split()),set('clip min max floor ceil round'.split()),set('mean median sum quantile softmax where rank prod I'.split()))
class SafeStop(Exception):
 def __init__(self,kind,line=0):self.kind,self.line=kind,line

def analyze(raw,path,expected,lines):
 if hashlib.sha256(raw).hexdigest()!=expected:raise SafeStop('document_sha')
 pos=0
 # Verify every byte slice and complete coverage before any decoding.
 for n,r in enumerate(lines,1):
  a,b=int(r['start']),int(r['end'])
  if r['path']!=path or int(r['line'])!=n or a!=pos or not a<b<=len(raw):raise SafeStop('line_coordinates',n)
  part=raw[a:b]
  if hashlib.sha256(part).hexdigest()!=r['sha256']:raise SafeStop('line_sha',n)
  if b<len(raw) and part[-1:]!=b'\n':raise SafeStop('line_termination',n)
  if b'\n' in part[:-1]:raise SafeStop('line_partition',n)
  pos=b
 if pos!=len(raw):raise SafeStop('incomplete_coverage')
 try:raw.decode('utf-8',errors='strict')
 except UnicodeError:raise SafeStop('invalid_utf8') from None
 calls=[];eligible=0;matched=0
 for r in lines:
  a,b=int(r['start']),int(r['end']);text=raw[a:b].decode('utf-8');lower=text.lower()
  mask=sum(1<<j for j,w in enumerate(WORDS) if w in lower)
  if mask!=int(r['mask']):raise SafeStop('line_mask',int(r['line']))
  if mask>>39 or any(w in lower for w in DENY):continue
  eligible+=1;accepted=[]
  for m in PATTERN.finditer(text):
   opening=m.end()-1;balance=1;closing=None
   for j in range(opening+1,len(text)):
    if text[j]=='(':balance+=1
    elif text[j]==')':balance-=1
    if balance==0:closing=j;break
   if closing is None or not text[opening+1:closing].strip():continue
   accepted.append((m.start(1),m.end(1),opening,closing,m.group(1)))
  if accepted:matched+=1
  for start,end,opening,closing,op in accepted:
   depth=sum(o<start<c for s,e,o,c,other in accepted)
   calls.append(dict(path=path,line=int(r['line']),start=a+len(text[:start].encode()),end=a+len(text[:end].encode()),op=op,depth=depth))
 ops=sorted({c['op'] for c in calls})
 summary=dict(path=path,eligible=eligible,matched=matched,calls=len(calls),nested=sum(c['depth']>0 for c in calls),ops='|'.join(ops))
 return calls,summary

def profile(summaries):
 masks={i:0 for i in range(8)};counts=[0,0,0];other_docs=0
 for s in summaries:
  ops=set(s['ops'].split('|')) if s['ops'] else set()
  mask=sum(1<<i for i,g in enumerate(GROUPS) if ops&g)
  masks[mask]+=1
  for i in range(3):counts[i]+=bool(mask&(1<<i))
  other_docs+=bool(ops-set.union(*GROUPS))
 return dict(group_document_counts=counts,intersection_masks={str(k):v for k,v in masks.items()},other_operation_documents=other_docs)
