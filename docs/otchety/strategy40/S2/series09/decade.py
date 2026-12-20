"""Interim ten-round economics from signed books. No new signal or strategy."""
import csv
import json
import sys
import re
import numpy as np
from k12dev import TEMP,sha,attempt
from .runner import FOLDER


def intervals(x):
    answer=set()
    for a in x:
        d=54*int(a['day'])
        answer.update((int(a['j']),d+t) for t in range(int(a['buy']),int(a['sell'])))
    return answer


def positions(x):
    return {(int(a['day']),int(a['j']),int(a['buy']),int(a['sell'])) for a in x}


def inspect(out,n):
    results=list(csv.DictReader((FOLDER/'RESULTS.csv').open()))
    assert n in (10,20,30,40) and len(results)>=n
    logs={x['id']:x['output'] for x in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
          if x['state']=='COMPLETE'}
    all_fills=set()
    slots=set()
    rows=[]
    for i,r in enumerate(results[:n],1):
        assert i==int(r['round'])
        path=FOLDER/r['verification']
        assert sha(path)==r['verification_sha256'] and sha(FOLDER/r['report'])==r['report_sha256']
        run,v=re.search(r'расчёт (\w+) и проверка (\w+) завершены',path.read_text()).groups()
        def checked(key,name):
            file=TEMP/key/name
            assert sha(file)==logs[key][name]
            return file
        doc=checked(run,'summary.json')
        assert json.loads(checked(v,'audit.json').read_text())['summary']==sha(doc)
        result=json.loads(doc.read_text())
        assert result['number']==377+i and result['decision']==r['decision']
        days=np.load(checked(run,'signals.npz'))['days'].astype('datetime64[D]')
        years=(int((days[-1]-days[0]).astype(int))+1)/365.25
        assert len(days)==1709 and str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30'
        goal=440000*years
        with np.load(checked(run,'base.npz')) as src:
            b={k:a[a['q']>0] for k,a in src.items()}
        s=result['scenarios']
        for k,rhs,shift in result['pairs']:
            x=b[k]
            key=str(377+i)+k
            a=s['base']['arms'][k]
            t=s['base']['tests'][k]
            e=s['base']['extra'][k]
            nfill=len(x)
            rights=positions(x)
            hours=intervals(x)
            ref=positions(b[rhs])
            holding=intervals(b[rhs])
            assert x['net'].sum()==round(a['net']*100)
            assert x['gross'].sum()==round(a['gross']*100)
            assert abs(a['net']+a['impact']+a['fee']-a['gross'])<1e-6
            cash=x['debit'].sum()/100
            pressure=x['over_in']|x['over_out']
            line=dict(key=key,pair=rhs,powered=int(t['powered']),goals=sum(t['goals']),count=nfill,
                      gross=a['gross'],fees=a['fee'],impact=a['impact'],net=a['net'],
                      turnover_debit=cash,goal=round(goal,2),short=round(goal-a['net'],2),
                      zero_cost_pct=a['gross']/(1.e5*years),
                      goal_per_buy=goal/nfill if nfill else None,
                      net_per_buy=a['net']/nfill if nfill else None,
                      gross_bp=a['gross']*1.e4/cash if cash else None,
                      cost_bp=(a['fee']+a['impact'])*1.e4/cash if cash else None,
                      needed_bp=goal*1.e4/cash if cash else None,
                      pressure=pressure.sum(),clean_net=x['net'][~pressure].sum()/100,
                      positive_gross=x['gross'][x['gross']>0].sum()/100,
                      positive_net=x['net'][x['net']>0].sum()/100,
                      paired=len(rights&ref),clock=len(hours),clock_shared=len(hours&holding),
                      unique_now=len(rights-all_fills),slots_new=len(hours-slots),
                      index_early=e['market'][0],index_late=e['market'][1],
                      p=t['blocks']['21']['p'],triple=t['adjusted'])
            for col in ('sharpe','annual_pct','drawdown_pct','positive_pct','exposure_pct','free_annual_pct'):
                line[col]=a[col]
            for col in ('cut','delta_cut'):
                line[col]=min(min(s[env]['extra'][k][col]) for env in ('base','b7','late','joint','b12'))
            all_fills|=rights
            slots|=hours
            rows.append(line)
    with (out/'TEN.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),len(all_fills),len(slots),goal)


if __name__=='__main__':
    with attempt(sys.argv[1],['runner.py','decade.py','RESULTS.csv'],FOLDER) as output:
        inspect(output,int(sys.argv[2]))
