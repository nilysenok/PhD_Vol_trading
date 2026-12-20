"""Descriptive overlap of already signed books after corrections."""
import numpy as np
import pandas as pd


def matches(a,b):
    joint = np.bitwise_count(a&b).sum(1,dtype=np.int64)
    size = np.bitwise_count(a|b).sum(1,dtype=np.int64)
    return joint,size


def contributions(x,y):
    low = np.minimum(x,y).sum(1)
    high = np.maximum(x,y).sum(1)
    return low,high


def safe_ratio(values):
    top,base=values
    return np.divide(top,base,out=np.full(len(base),np.nan),where=base>0)


def packed(a):
    flat=np.ravel(a)
    return np.packbits(np.pad(flat,(0,(-flat.size)%64))).view('uint64')


def sample(b,months):
    h=b['main_held'][-1765*9:]!=0
    f=b['main_fills'][-1765*9:]
    assert f.shape==h.shape==(1765*9,17)
    m=months[-1765:]
    if 'months' in b and len(b['months'])>=1765:
        np.testing.assert_array_equal(m,b['months'][-1765:])
    np.testing.assert_array_equal(np.unique(m),np.arange(540,624))
    pnl=(b['main_G'][-1765:]-b['main_C'][-1765:])*100/17
    by_name=np.zeros((84,17))
    np.add.at(by_name,m-540,pnl)
    return packed(f>0),packed(f<0),packed(h),by_name.ravel()


def describe(books):
    keys=list(books)
    b,s,h,v=[np.stack(col) for col in zip(*books.values())]
    positive=np.maximum(v,0.)
    negative=np.maximum(-v,0.)
    totals={k:[] for k in ('buy','sell','hour','profit','loss')}
    for i in range(len(keys)-1):
        for tag,arr in zip(totals,(b,s,h,positive,negative)):
            fn=contributions if tag in ('profit','loss') else matches
            totals[tag].append(safe_ratio(fn(arr[i],arr[i+1:])))
    a,z=np.triu_indices(len(keys),k=1)
    graph=pd.DataFrame({k:np.concatenate(rows) for k,rows in totals.items()})
    return graph.assign(left=np.array(keys)[a],right=np.array(keys)[z])


def run_graph(frame,months):
    import history189,history229,history269,history309
    from cluster309 import cluster
    rows,calendar={},[]
    keep=frame[frame.current]
    for source in (history189,history229,history269,history309):
        for label,file,_,original in source.records():
            for half in ('h1','h2'):
                part=cluster(original['controls']['K0']['coverage'][half])
                if part['fixed_blocked']:
                    assert original['bootstrap']['nonpositive']>=5
                calendar.append(dict(name=label,half=half,**part))
            if label not in keep.index:
                continue
            with np.load(file,allow_pickle=False) as b:
                obs=sample(b,months)
            assert abs(obs[-1].sum()-keep.at[label,'net'])<1.e-7
            assert label not in rows
            rows[label]=obs
    assert set(rows)==set(keep.index)
    graph=describe(rows)
    assert len(graph)==len(keep)*(len(keep)-1)//2
    latest=graph.left.isin(keep.index[keep.series==6])|graph.right.isin(keep.index[keep.series==6])
    print('## Пересечение фактических решений\n')
    print('~~~')
    for mask,title in [(np.ones(len(graph),bool),'все'),(latest,'с шестой')]:
        pairs=graph.loc[mask]
        print(title,len(pairs))
        for field in ('buy','sell','hour','profit','loss'):
            z=pairs[field]
            print(field,'missing',z.isna().sum(),'exact',int(z.eq(1).sum()),
                  'quantiles',z.quantile([0,.1,.5,.9,1]).round(6).tolist())
    print('~~~\n')
    counts=[]
    order={label:i for i,label in enumerate(keys)}
    offsets=[[] for label in keys]
    for i,(l,r) in enumerate(zip(a,z)):
        offsets[l].append(i)
        offsets[r].append(i)
    for label in keep.index:
        t=graph.iloc[offsets[order[label]]]
        best=dict(name=label)
        for k in ('buy','sell','hour','profit','loss'):
            if t[k].isna().all():
                continue
            closest=t.loc[t[k].idxmax()]
            best['max_'+k]=closest[k]
            best['nearest_'+k]=closest.right if closest.left==label else closest.left
            best['same_'+k]=int(t[k].eq(1).sum())
        counts.append(best)
    cal=pd.DataFrame(calendar).set_index(['name','half'])
    assert len(cal)==2*len(frame)
    return pd.DataFrame(counts).set_index('name'),cal
