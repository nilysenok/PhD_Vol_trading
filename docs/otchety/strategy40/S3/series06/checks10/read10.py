"""Condensed reproduction of a completed ten-round audit, no further data access."""
import json
from pathlib import Path
import sys
import numpy as np


def show(n):
    rows = list(map(json.loads,Path(f'logTEN{n}.jsonl').read_text().splitlines()))
    assert rows[-1]['event']=='COMPLETE'
    counts = []
    def limits(a):
        return [round(100*a[what]/a['ways'],3) for what in ('low','high')]
    for r in rows:
        if r['event']=='DISTRIBUTION':
            a,b,u = r['h1'],r['h2'],r['joint']
            mark = r['levels']
            test = (mark['sharpe']>=.620 and mark['dd']>=-34.9 and mark['wr']>=51.6
                    and mark['ret']>=16.4)
            if r['name']!='264C':
                counts.append([test,min(a['total'],b['total'])>0,min(a['omit1'],b['omit1'])>0,
                     min(a['omit2'],b['omit2'])>0,min(r['K0h1'],r['K0h2'])>0,
                     min(r['K1h1'],r['K1h2'])>0,min(limits(u))])
            print(r['name'],r['count'],*limits(u),'monthly',*[x['positive'] for x in (a,b)],
                  'omit1',*[round(x['omit1'],3) for x in (a,b)],
                  'omit2',*[round(x['omit2'],3) for x in (a,b)])
            if r['name'] in ['264C','275C',*rows[-1]['order']]:
                for v in (a,b):
                    print('half',*limits(v),v['nonpositive'],v['emptyblocks'],v['phase_negative'])
        if r['event']=='EPISODES':
            print('details',r['name'],r['closest'])
            for k,v in r['books'].items():
                p = v.get('pair')
                print(k,v['episodes'],v['tickets'],v['monthly'],v['h1']['episodes'],v['h2']['episodes'],
                      v['h1']['quarters'],v['h2']['quarters'],v['episode_hours'][1],v['held_hours'][1],
                      v['trade_hours'][1],v['short'],round(v['short_pp'],2),v['long'],
                      round(v['long_pp'],2),round(v['best3'],2),
                      [p['common'],p['same_buy'],round(p['held_overlap'],3),
                       round(p['top3_common'],2),round(p['h1']['equal'],2),round(p['h2']['equal'],2)]
                      if p else [])
    matrix = np.array(counts)
    print('counts',matrix[:,:-1].sum(0),'minimum',matrix[:,-1].min())
    both = matrix[:,1]>0
    print('both positive, plus trim, equal K0 and both',both.sum(),matrix[both,2].sum(),
          matrix[both,3].sum(),matrix[both,4].sum(),(matrix[both,4]*matrix[both,5]).sum())


if __name__=='__main__':
    show(int(sys.argv[1]))
