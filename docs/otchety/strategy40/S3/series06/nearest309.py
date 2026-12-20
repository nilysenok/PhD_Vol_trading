"""Build both sides of the comparison from the explicit labels in the resulting table."""
from over309 import describe,sample,pd,np


def nearest(graph,keep):
    counts=[]
    offsets={k:[] for k in keep.index}
    for i,(l,r) in enumerate(zip(graph.left,graph.right)):
        assert l!=r
        offsets[l].append(i)
        offsets[r].append(i)
    for label in keep.index:
        t=graph.iloc[offsets[label]]
        assert len(t)==len(keep)-1 and set(t.left)|set(t.right)==set(keep.index)
        best=dict(name=label)
        for k in ('buy','sell','hour','profit','loss'):
            if t[k].isna().all():
                continue
            closest=t.loc[t[k].idxmax()]
            best['max_'+k]=closest[k]
            best['nearest_'+k]=closest.right if closest.left==label else closest.left
            best['same_'+k]=int(t[k].eq(1).sum())
        counts.append(best)
    return pd.DataFrame(counts).set_index('name')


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
    cal=pd.DataFrame(calendar).set_index(['name','half'])
    assert len(cal)==2*len(frame)
    return nearest(graph,keep),cal
