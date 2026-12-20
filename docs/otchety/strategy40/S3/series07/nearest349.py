"""Use the statement of overlap fixed in 309. Append signed observed trials only."""
from nearest309 import nearest,describe,sample,pd,np


def run_graph(frame,months):
    import history189,history229,history269,history309,history349
    from cluster309 import cluster
    rows,calendar={},[]
    keep=frame[frame.current]
    for source in (history189,history229,history269,history309,history349):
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
    latest=graph.left.isin(keep.index[keep.series==7])|graph.right.isin(keep.index[keep.series==7])
    print('## Пересечение фактических решений\n')
    print('~~~')
    for mask,title in [(np.ones(len(graph),bool),'все'),(latest,'с седьмой')]:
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
