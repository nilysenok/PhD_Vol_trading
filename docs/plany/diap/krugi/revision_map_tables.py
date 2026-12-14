"""Display only the already verified map and Pareto projections, no trades."""
from collections import Counter
import re
from revision_joint_verify import check


def tables(p,m):
    r = m['registry']
    links = set()
    for nom,x in r.items():
        key = 'r/'+str(x['record'])
        old = p['rows'][key][3]
        if old[:5]!=[str(x['krug']),x['strategy'],nom,x['hash'],str(x['parent'] or '')]:
            raise ValueError('registry identity')
        links.add(key)
    if links!={k for k in p['rows'] if k.startswith('r/')}:
        raise ValueError('missing registry ID')
    logs,other = set(),Counter()
    for name,v in m['logs'].items():
        if v['status']!='OK':
            other[v['status']] += 1
        for start,end,kind in v['ranges']:
            if kind=='ROW' and v['round'] and 1<=v['round']<=99 and re.fullmatch(
                    r'prosmotry_c([0-9]+)([a-z][a-z0-9_]*|_[a-z0-9_]+)?_S([56])\.csv',name):
                logs.update(f'p/{name}/{i}' for i in range(start,end+1))
            else:
                other[kind] += end-start+1
    if logs!={k for k in p['rows'] if k.startswith('p/')}:
        raise ValueError('missing log ID')
    print('linked',len(links),len(logs),len(m['centres']),dict(other))
    print('remaining',sorted(set(p['rows'])-links-logs-m['centres'].keys()))
    print('gaps',Counter(v['status'] for v in m['gaps'].values()))
    print('unknown',[k for k,v in m['gaps'].items() if v['status']=='UNKNOWN'])
    fields = ['filtr_obem','top_n','vtoroe','vhod_s','vyhod_okno','portfel','otbor_bumag',
              'vyhod_rost','vyhod_plyus','chast_vyhod','ryad_signala','predel_ubytka_dnya_pct',
              'vtoroe top_n','vtoroe vhod_s','vtoroe vyhod_okno','vtoroe top_n vhod_s vyhod_okno',
              'portfel filtr_obem','portfel otbor_bumag']
    for s in ('S5','S6'):
        rows = [v for v in r.values() if v['strategy']==s]
        first = [v for v in rows if v['parent'] is None]
        print(s,'rows/first/changed',len(rows),len(first),sum(v['changed'] for v in rows))
        print('legacy',Counter((v['empty'],v['legacy_admit']) for v in rows))
        print('cross',Counter((v['class'],v['parent'] is None) for v in rows))
        print('closures',Counter((x['failed'],x['economic'],x['later']) for k,x in m['centres'].items() if ':'+s in k))
        for test in fields:
            keep = [v for v in first if all(k in (v['ops'] or {}) for k in test.split())]
            print(test,len(keep),sorted(v['first'] for v in keep)[:2])


if __name__=='__main__':
    tables(*check())
