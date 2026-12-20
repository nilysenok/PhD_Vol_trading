"""Synthetic verification of positions and records only. No library callback or score call."""
from time import perf_counter
from resource import getrusage,RUSAGE_SELF
import numpy as np
import pandas as pd
from source_s606 import SYMBOLS,SCHEMAS,NAMES,require,execute,index


def replay(books):
    positions=books["Q"]["primary"]["tables"]["positions"]
    contexts={k:{"bars":x.reset_index(drop=True)} for k,x in positions.groupby("ticker",sort=False)}
    require(set(contexts)==set(SYMBOLS),"replay universe")
    start=perf_counter()
    clocks=index("independent",contexts)
    load=perf_counter()-start
    size=sum(c.raw.memory_usage(index=True,deep=True).sum()+np.asarray(c.kept).nbytes
             for c in clocks.values())
    result=dict(bars=len(positions),seen=sum(len(c.kept) for c in clocks.values()),
                arrays=int(size),index_seconds=load,sparse=0.,full=0.,books=0)
    for i,p in enumerate(NAMES[1:]):
        x=books[p]["primary"]["tables"]
        for sparse in ((True,False) if i%2 else (False,True)):
            start=perf_counter()
            vectors,bundle=execute("independent",contexts,x["events"],clocks if sparse else None)
            result["sparse" if sparse else "full"]+=perf_counter()-start
            for t,frame in x["positions"].groupby("ticker"):
                np.testing.assert_array_equal(vectors[t],frame.position.to_numpy())
            for key in SCHEMAS:
                pd.testing.assert_frame_equal(x[key],bundle[key],check_dtype=False,check_exact=True)
        result["books"]+=1
    result["peak_process_raw"]=getrusage(RUSAGE_SELF).ru_maxrss
    return result
