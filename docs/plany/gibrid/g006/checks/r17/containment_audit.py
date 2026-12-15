"""Supplementary raw display containment; distinct from nearest-digit and K569 tests."""
from fractions import Fraction as Q
from compare_forecasts import author
from storage import HERE,write

notes=[];counts={};checked=0
for file in ('R17_EARLY_LEDGER','dates','feature_prediction'):
    count=0
    for number,r in enumerate(author(file),2):
        for field,text in r.items():
            if not text or not r.get(field+'_lo','')or not r.get(field+'_hi',''):continue
            v,lo,hi=Q(text),Q(r[field+'_lo']),Q(r[field+'_hi']);checked+=1
            if not lo<=v<=hi:
                count+=1
                notes.append(dict(file=file+'.csv.gz',csv_line=number,field=field,
                    key={k:r[k]for k in ('branch','block','h','kind','rule','ticker','tp')if k in r},
                    value=text,lo=r[field+'_lo'],hi=r[field+'_hi']))
    counts[file]=count
write(HERE/'SUPPLEMENTARY_TEXT_CONTAINMENT.jsonl.gz',notes)
write(HERE/'SUPPLEMENTARY_TEXT_CONTAINMENT_SUMMARY.jsonl.gz',[dict(checked=checked,notes=len(notes),by_file=counts)])
print(dict(checked=checked,notes=len(notes),by_file=counts))
