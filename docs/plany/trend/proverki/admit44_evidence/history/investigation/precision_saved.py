"""Saved-only investigation, no raw loader/strategy import or historical U6."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
RUN=Path('/tmp/trend44_run/docs/plany/trend/cel')
OUT=Path('/tmp/trend44_admit/investigation/precision_result.json')


def main():
    with (RUN/'reestr.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['krug']=='44']
    with (RUN/'selection44.csv').open() as f:side={r['name']:r for r in csv.DictReader(f)}
    errors=[];points=[]
    for r in rows:
        path=RUN/r['name']/'daily.parquet'
        q=pd.read_parquet(path,filters=[('date','>=',pd.Timestamp('2015-01-05')),('date','<',pd.Timestamp('2021-12-31'))])
        assert pd.Timestamp(q.date.max())<=pd.Timestamp('2021-12-30')
        per=[]
        for _,z in q.groupby('ticker',sort=True):
            z=z.sort_values('date');net=(z.g_close-z.cost).values;live=abs(z.pos.to_numpy())>0;n=len(z)
            cum=np.cumsum(net/float(z.scale.iloc[0]))
            per.append({'n':n,'ret252':round(float(sum(net))*100/(n/252),2),
                        'dd':-round(float(np.max(np.maximum.accumulate(cum)-cum))*100,2),
                        'wr':round(float(np.mean(net[live]>0))*100,1) if live.any() else 0.,'active':int(live.sum())})
        ret=float(np.mean([p['ret252'] for p in per]));factor=float(np.mean([p['n'] for p in per]))/252/7
        own={'ret_k':float(f'{ret*factor:.10g}'),'dd':float(np.mean([p['dd'] for p in per])),
             'wr':float(np.mean([p['wr'] for p in per])),
             'wr_t':float(np.mean([p['wr'] for p in per if p['active']]))}
        serialized_ret=float('%.10g'%ret);rendered_calendar=float('%.10g'%(serialized_ret*factor))
        p={'num':int(r['num']),'name':r['name'],'ret252_own':ret,'ret252_rawCSV':r['ret'],
           'ret252_serialized10g':serialized_ret,'calendar_factor':factor,'calendar_own':own['ret_k'],
           'calendar_serialize_before_factor':rendered_calendar,'calendar_rawCSV':r['ret_k'],
           'calendar_sidecar_rawCSV':side[r['name']]['ret_calendar']}
        points.append(p)
        for field,v in own.items():
            errors.append({'num':int(r['num']),'name':r['name'],'field':'registry.'+field,
                           'own':v,'own_repr':repr(v),'saved':float(r[field]),'rawCSV':r[field],
                           'difference':v-float(r[field]),'abs_difference':abs(v-float(r[field]))})
    errors.sort(key=lambda x:x['abs_difference'],reverse=True)
    result={'scope':'24saved development only; no rawmarket/models/U6','points':points,'errors':errors,
            'rows':len(rows),'filters':"date>=2015-01-05,date<2021-12-31"}
    with OUT.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({'largest':errors[:5],'affected_points':[p for p in points if abs(p['calendar_own']-float(p['calendar_rawCSV']))>=1e-8]},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
