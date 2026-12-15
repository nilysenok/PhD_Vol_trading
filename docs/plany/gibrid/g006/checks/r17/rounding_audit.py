"""Supplementary last-decimal-cell check, explicitly stronger than K569 export tolerance."""
from fractions import Fraction as Q
from decimal import Decimal
from compare_forecasts import author
from storage import HERE,write

notes=[];checked=0;counts={}
for file in ('R17_EARLY_LEDGER','dates','feature_prediction'):
    count=0
    for number,row in enumerate(author(file),2):
        for field,text in row.items():
            if not text or not row.get(field+'_lo','')or not row.get(field+'_hi',''):continue
            v,lo,hi=Q(text),Q(row[field+'_lo']),Q(row[field+'_hi']);checked+=1
            exp=Decimal(text).as_tuple().exponent;unit=Q(10**exp)if exp>=0 else Q(1,10**(-exp))
            if v+unit/2<lo or v-unit/2>hi:
                count+=1
                notes.append(dict(file=file+'.csv.gz',csv_line=number,field=field,
                    key={k:row[k]for k in ('branch','block','h','kind','rule','ticker','tp')if k in row},
                    value=text,lo=row[field+'_lo'],hi=row[field+'_hi'],
                    distance_last_digit_units=float(max(lo-v,v-hi,Q(0))/unit),
                    K569_distance=float(max(lo-v,v-hi,Q(0)))))
    counts[file]=count
write(HERE/'SUPPLEMENTARY_TEXT_ROUNDING.jsonl.gz',notes)
write(HERE/'SUPPLEMENTARY_TEXT_ROUNDING_SUMMARY.jsonl.gz',[dict(checked_cells=checked,notes=len(notes),by_file=counts,
    interpretation='Extra nearest-last-decimal property, not the registered K569 tolerance criterion')])
print(dict(checked=checked,notes=len(notes),by_file=counts))
