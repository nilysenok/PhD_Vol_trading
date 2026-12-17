"""Independent complete finite maps; pure bytes, no filesystem/network/model."""
from datetime import date,timedelta
from decimal import Decimal,InvalidOperation
from ..source_alfred_bulk_parity.metadata import Schema,inspect,need,ParityStop
from ..source_alfred_bulk_parity.parity import raw_rows
MISSING=('.', '')

def raw_maps(body,row):
    ds=tuple(row['vintages'].split())
    schema=Schema(row['series'],ds,row['obs_start'],row['obs_end'],'README.txt',
        'vintages_starting_'+ds[0]+'.csv',max_uncompressed=5000000)
    meta=inspect(body,schema)
    raw=raw_rows(meta['data_remainder'],',',len(ds)+1,row['obs_start'],row['obs_end'])
    order=meta['vintage_order']
    need(order==ds,'exact ordered vintage columns')
    for observed,values in raw.items():
        for vintage,token in zip(ds,values):
            if str(observed)>vintage:need(token in MISSING,'future nonmissing before Decimal')
    result={}
    for index,vintage in enumerate(ds):
        end=date.fromisoformat(vintage);start=end-timedelta(days=21);finite={}
        for d,values in raw.items():
            token=values[index]
            if start<=d<=end and token not in MISSING:
                finite[str(d)]=token
        result[(row['series'],vintage)]=finite
    return result

def parse_maps(raw,number=Decimal):
    result={}
    for key,cells in raw.items():
        finite={}
        for d,token in cells.items():
            try:value=number(token)
            except (InvalidOperation,ValueError) as e:raise ParityStop('invalid finite candidate') from e
            need(value.is_finite(),'non-finite candidate');finite[d]=value
        result[key]=finite
    return result

def maps(body,row,number=Decimal):return parse_maps(raw_maps(body,row),number=number)

def state(series,vintage,finite):
    origin=date.fromisoformat(vintage)+timedelta(days=2)
    observed=max(finite) if finite else None
    d=date.fromisoformat(observed) if observed else None
    return dict(api_version='LAST_FINITE21_V1',origin=str(origin),series=series,vintage=vintage,
        known=observed is not None,status='KNOWN_FINITE' if observed else 'NO_FINITE_IN_WINDOW',
        value=finite[observed] if observed else None,observation_date=observed,
        age_at_origin_days=(origin-d).days if d else None,
        age_at_vintage_days=(date.fromisoformat(vintage)-d).days if d else None)

def compare_maps(bank,solo):
    need(set(solo)<=set(bank),'frozen V2 keys outside full bank')
    for key,finite in solo.items():
        need(set(bank[key])==set(finite),'FULL finite support mismatch: '+str(key))
        need(all(bank[key][d]==value for d,value in finite.items()),'exact finite value mismatch: '+str(key))
    return len(solo)

def pairs(states):
    out=[]
    for vintage in sorted({v for _,v in states}):
        a=states[('VIXCLS',vintage)];b=states[('VXVCLS',vintage)]
        aligned=a['known'] and b['known'] and a['observation_date']==b['observation_date']
        if aligned:
            need(a['age_at_origin_days']==b['age_at_origin_days'],'aligned origin ages differ')
            need(a['age_at_vintage_days']==b['age_at_vintage_days'],'aligned vintage ages differ')
        out.append(dict(vintage=vintage,aligned=bool(aligned),status='SAME_OBSERVATION_DATE' if aligned else 'NOT_ALIGNED',
            VIX_observation_date=a['observation_date'],VXV_observation_date=b['observation_date']))
    return out
