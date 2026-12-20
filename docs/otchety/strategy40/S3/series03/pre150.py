"""Cross-book diagnostics restricted to the sealed 148 ledgers before proposing any new trial."""
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'series02'))
from timing148 import load,a


def compare():
    x = load()
    ds = a.read_dates()
    c,b = x['C'],x['K1']
    for h in ('h1','h2'):
        part = a.rubrics(ds)[h]
        delta = (c['net']-b['net'])[part]
        rights = c['rights'][part].astype(int)-b['rights'][part].astype(int)
        print(h,'same composition',int((~rights.any(1)).sum()),'of',int(part.sum()))
        for relation in (-1,0,1):
            ix = rights==relation
            print(h,relation,ix.sum(),np.round(delta[ix].sum(),4))
        for key in ('C','G','K1'):
            change = np.where(x[key]['change']&part)[0]
            print(key,'intervals',np.percentile(np.diff(change),[0,25,50,75,100]),'count',len(change))
        for key in ('C','K1'):
            r = x[key]['rights']
            begins = np.where(r&~np.vstack((np.zeros((1,17),bool),r[:-1]))&part[:,None])
            counts = []
            for t,j in zip(*begins):
                off = np.where(~r[t:,j])[0]
                end = t+off[0] if off.size else len(r)
                counts.append([end-t,x[key]['spent'][t:end,j].sum(),x[key]['net'][t:end,j].sum()])
            counts = np.asarray(counts)
            print(key,'starts',len(counts),'never active',int((counts[:,1]==0).sum()),
                  'median length',np.median(counts[:,0]),'at most week',int((counts[:,0]<=5).sum()))


if __name__=='__main__':
    compare()
