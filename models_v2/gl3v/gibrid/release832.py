"""K835 frozen coefficient release after independent training certification."""
import io
import json
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .screen614 import evaluate
from .screen686 import pack
from . import pair591 as p
from .train832 import OUT,RULES,inputs,features


def decisions(result):
    ledger,groups=result['ledger'],result['groups']
    support=pd.read_csv(OUT/'readiness.csv')
    for (tag,h),meta in support.groupby(['branch','h']):
        sub=ledger[(ledger.branch==tag)&(ledger.h==h)]
        loss=sub.pivot(index='block',columns='rule',values='loss')
        mae=sub.pivot(index='block',columns='rule',values='mae')
        rmse=sub.pivot(index='block',columns='rule',values='rmse')
        names=groups[(groups.branch==tag)&(groups.h==h)&(groups.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        baseline=[k for k in loss.columns if k not in RULES]+['O832','D832','P832']
        for rule in ('C832','S832'):
            refs=baseline+(['S832'] if rule=='C832' else ['C832'])
            good=(loss[rule]+1e-12<loss[refs].min(1))
            good&=(mae[rule]<=mae.XP)&(mae[rule]<=mae.L_J)&(rmse[rule]<=rmse.XP)&(rmse[rule]<=rmse.L_J)
            good&=meta.set_index('block').ready.eq(1)
            quarters=good.index.str.contains('Q')
            wins=int(good[quarters].sum());outer=int(good[~quarters].item())
            personal=int((names[rule]+1e-12<names[refs].min(1)).sum())
            yield dict(branch=tag,h=h,rule=rule,wins=wins,outer=outer,names=personal,
                       passed=int(wins*4>=quarters.sum()*3 and outer and personal>=9))


def main():
    validation=json.loads((ROOT/'review_832/training_validation.json').read_text())
    assert validation['passed'] and validation['tasks']==270
    assert not list(OUT.glob('issue_*'))
    stream=io.BytesIO();out=dict(ledger=[],groups=[])
    certificates=pd.read_csv(OUT/'training.csv')
    from .screen591 import source
    for tag,yr in [('full',2016),('T2019',2018)]:
        data,f,blocks,ratio=inputs(tag,yr);names=list(data['names'])
        frame=source(f'{yr}-12-31')
        for block in pd.unique(blocks):
            if block.startswith('2014'):continue
            now=blocks==block;s=data['s'][now]
            for k,h in enumerate((1,5,22)):
                design=features(data,ratio,k)
                original=dict(np.load(ROOT/f'early_828/evaluate_{tag}_{block}_{h}.npz'))
                np.testing.assert_array_equal(original['s'],s)
                forecasts={('Q828' if key=='Q' else 'X828' if key=='X' else 'S828' if key=='S' else 'D821' if key=='D' else 'R821' if key=='R' else key):value
                           for key,value in original.items() if key not in ('s','y','names')}
                extras={}
                for rule,x in design.items():
                    fit=np.load(OUT/f'training/{tag}_{block}_{h}_{rule}.npz')
                    beta=fit['beta'];assert (abs(beta).sum(1)<=.5+1e-10).all()
                    shift=(x[now]*beta[None]).sum(2)
                    shift=np.where(data['ok'][now],shift,0.)
                    assert (abs(shift)<=.5+1e-10).all()
                    np.testing.assert_array_equal(f[now,:,k],original['L_J'])
                    forecast=f[now,:,k]*np.exp(shift)
                    assert np.isfinite(forecast).all() and (forecast>0).all()
                    forecasts[rule]=forecast
                    extras[rule+'_beta']=beta;extras[rule+'_x']=x[now]
                with (OUT/f'issue_{tag}_{block}_{h}.npz').open('xb') as file:
                    np.savez_compressed(file,s=s,y=original['y'],f=f[now,:,k],ok=data['ok'][now],
                                        names=names,**extras,**forecasts)
                hashes={rule:pack(stream,value) for rule,value in forecasts.items()}
                tables=dict(ledger=[],groups=[])
                evaluate(names,s,block==str(yr),original['y'],forecasts,p.query(frame,s,names)['t'],hashes,tables)
                for key,rows in tables.items():out[key].extend(dict(branch=tag,block=block,h=h,**row) for row in rows)
                print(tag,block,h,flush=True)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['decision']=pd.DataFrame(decisions(result))
    for key,table in result.items():
        with (OUT/(key+'.csv')).open('xb') as file:file.write(table.to_csv(index=False).encode())
    with (OUT/'stream.bin').open('xb') as file:file.write(stream.getvalue())


if __name__=='__main__':main()
