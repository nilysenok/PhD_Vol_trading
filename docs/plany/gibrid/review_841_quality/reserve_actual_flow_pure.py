"""Complete1296 fake audit and attempt preservation, no real artifact decoder."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from datetime import date,timedelta
from contextlib import redirect_stdout
from io import StringIO
import csv,json,copy,numpy as np
from . import reserve_actual as A,reserve_actual_gate as G,reserve_actual_tables as T,reserve_actual_inputs as I,reserve_actual_t as C,reserve_reference as R

def write(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def check():
    names=[str(i) for i in range(17)];history=[str(date(2014,1,1)+timedelta(days=i)) for i in range(1826)]
    source={name:(history,[1.+j*.001*(1 if i%2 else -1)/10 for j in range(len(history))]) for i,name in enumerate(names)}
    tables=dict(ledger=[],groups=[],days=[],decision=[]);exposures=[];data={};head={};stats_by={};gain_by={};support={}
    for number,key in enumerate(sorted(G.keys()),1):
        tag,block,text=key.split('_');h=int(text);year=int(block[:4]);month=1 if 'Q' not in block else 1+3*(int(block[-1])-1)
        axis=np.array([np.datetime64(date(year,month,5))+j for j in range(3)]);y=np.array([[.4+i/30+h/500+j/100 for i in range(17)] for j in range(3)]);y[0,0]=np.nan;y[1,16]=0.
        forecast={r:np.full((3,17),.7+j*.02+h/1000) for j,r in enumerate(R.RULES)}
        local,groups,days,stats,gains=T.compute(names,axis,y,forecast,C.matrix(source,axis,names));context=dict(branch=tag,block=block,h=h)
        tables['ledger'].extend(dict(**context,rule=r,**values) for r,values in local.items())
        if 'Q' not in block:
            tables['groups'].extend(dict(**context,rule=r,axis=label,key=k,**v) for (r,label,k),v in groups.items());tables['days'].extend(dict(**context,control=r,date=d,gain=v) for (r,d),v in days.items());gain_by[(tag,h)]=gains
        stats_by.setdefault((tag,h),{})[block]=stats;support.setdefault((tag,h),{})[block]=True
        data[key]=(np.array(names),axis,y,forecast);head[key]=dict(actual_support=True)
        exposures.append(dict(key=key,ledger_rows=24,counter_after=227246+24*number,labels_sha256=T.value_hash(y),forecasts_sha256={r:T.value_hash(forecast[r]) for r in R.RULES},rules=list(R.RULES)))
    for (tag,h),table in stats_by.items():
        result=R.decision(list(table),'2016' if tag=='full' else '2018',table,gain_by[(tag,h)],support[(tag,h)]);tables['decision'].append(dict(branch=tag,h=h,rule='S841',**result))
    with TemporaryDirectory() as temp:
        folder=Path(temp);out=folder/'data';out.mkdir()
        for name,rows in tables.items():write(out/(name+'.csv'),rows)
        (out/'EXPOSURE.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in exposures))
        metadata=dict(heads=head,identity=dict(arrays={k:{} for k in G.keys()},old840_exposure={k:{} for k in G.keys()}),lineage=dict(fixed17=names,source_path='fiction',source_file_sha256='fixture',records={k:dict(civil_native={}) for k in G.keys()}),auth=dict(independent_actual_review='fiction'),receipt=dict(passed=sum(r['passed'] for r in tables['decision'])))
        def loader(root,key,*args):return data[key]
        with patch.object(A,'HERE',folder),patch.object(G,'OUT',out),patch.object(G,'gate',return_value=metadata),patch.object(G,'sha',return_value='fixture'),patch.object(I,'load',loader),patch.object(C,'load_source',return_value=source),redirect_stdout(StringIO()):
            result=A.run();assert result['ledger']==1296 and result['decisions']==6 and result['all_exposure_rows']==54 and result['all_group_rows']==len(tables['groups'])
            changed=copy.deepcopy(tables['groups']);pair=[r for r in changed if r['rule']=='S841' and r['axis']=='t'][:2]
            assert len(pair)==2;pair[0]['dq']+=.0001;pair[1]['dq']-=.0001;write(out/'groups.csv',changed)
            try:A.run(check=True)
            except AssertionError:pass
            else:raise AssertionError('t-only conservation-preserving error accepted')
            write(out/'groups.csv',tables['groups'])
            try:A.run()
            except FileExistsError:pass
            else:raise AssertionError('audit partial/repeat intent overwritten')
    return dict(passed=True,fake_files=54,fake_ledger=1296,exact_full_groups=True,exact_full_daily=True,exact_exposure54=True,audit_intent_exclusive=True,t_conservation_preserving_error_rejected=True,actual_decoders=0)
if __name__=='__main__':print(check())
