"""Compare the marginal benefit of completed groups of ten from public reports only."""
import csv
import hashlib
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def cells(line):
    return [v.strip() for v in line.strip('|').split('|')]


def rows(n,expected):
    path = ROOT/f'REPORT{n}.md'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected['report_sha256']
    lines = [cells(z) for z in path.read_text().splitlines() if z.startswith('| ')]
    for k,v,w in zip('ABC','DEF','GIJ'):
        out, = (z for z in lines if z[:2]==[k,'main'] and len(z)==14)
        coverage=True
        for half in ('h1','h2'):
            entry, = (z for z in lines if z[:3]==[k,half,'H'] and len(z)==12)
            for ref in (v,w):
                pair, = (z for z in lines if z[:3]==[k,ref,half] and len(z)==6)
                coverage &= int(pair[3])>=12 and int(pair[4])>=3
            coverage &= int(entry[7])>=12 and int(entry[8])>=3
        yield str(n)+k,int(out[2]),int(out[5]),float(out[-2]),float(out[-1]),coverage


if __name__=='__main__':
    records = list(csv.DictReader((ROOT/'RESULTS.csv').open()))
    for i in range(len(records)//10):
        ids = range(10*i,10*i+10)
        values = [v for j in ids for v in rows(j+270,records[j])]
        a = np.array([v[1:] for v in values],float)
        print(i+1,'inputs, no change, 1, <=5, cover, positive, cost>0',len(values),
              (a[:,0]==0).sum(),(a[:,0]==1).sum(),(a[:,0]<=5).sum(),
              a[:,4].sum(),(a[:,3]>0).sum(),(a[:,2]>0).sum())
        print('median stops, rebuys, fee, delta',np.median(a[:,:4],axis=0),'max',a[:,3].max())
        print('positive full difference with coverage',[v[0] for v in values if v[4]>0 and v[5]])
