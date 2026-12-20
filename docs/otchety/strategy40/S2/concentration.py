"""One row per primary arm, verified by exact attempt paths from each proof."""
import csv
import json
import re
import sys
import numpy as np
from k12dev import TEMP, HERE, sha


def read_checked(row, journal):
    proof = HERE / row['verification']
    assert sha(proof)==row['verification_sha256']
    run,check=re.search(r'расчёт (\w+) и проверка (\w+) завершены',proof.read_text()).groups()
    def source(name,path):
        f=TEMP/name/path
        assert journal[name]['output'][path]==sha(f)
        return f
    summary=source(run,'summary.json')
    audit=json.loads(source(check,'audit.json').read_text())
    assert audit['source']==run and audit['summary']==sha(summary)
    dates=np.load(source(run,'signals.npz'))['days']
    mask=dates.astype('datetime64[Y]').astype(int)+1970==2020
    s=json.loads(summary.read_text())['scenarios']
    with np.load(source(run,'base.npz')) as base:
        for k in 'ABC':
            b=base[k]
            net=np.zeros(len(dates),dtype=np.int64)
            np.add.at(net,b['day'],b['net'])
            a=s['base']['arms'][k]
            if run.startswith('r76'):
                carry=b[b['sell']>=54]
                np.add.at(net,carry['day'],-carry['next_net'])
                np.add.at(net,carry['day']+1,carry['next_net'])
            assert net.sum()==round(a['net']*100)
            no3=net.sum()-np.sort(net)[-3:].sum()
            assert abs(no3/100000/(len(dates)-3)-a['without_top3'])<1e-10
            yield [int(row['round'])+57,k,run,check,net.sum(),int(min(a['halves'])>0),
                   no3,net[~mask].sum(),round(s['joint']['arms'][k]['net']*100)]


def main():
    journal={r['id']:r for r in map(json.loads,(HERE/'journal.jsonl').read_text().splitlines())
             if r['state']=='COMPLETE'}
    rows=[r for row in csv.DictReader((HERE/'RESULTS.csv').open()) for r in read_checked(row,journal)]
    table=np.array([r[4:] for r in rows],dtype=np.int64)
    for label,subset in [('58–67',table[:30]),('all',table),('last 3',table[-9:])]:
        print(label,len(subset),(subset>0).sum(axis=0))
    if '--save' in sys.argv:
        with (HERE/'CONCENTRATION.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow('round,arm,run,audit,net_kopecks,both_positive,no_top3_kopecks,no_2020_kopecks,joint_kopecks'.split(','))
            w.writerows(rows)


if __name__=='__main__':
    main()
