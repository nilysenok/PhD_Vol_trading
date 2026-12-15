"""Re-evaluate registered derived mean contrasts only, on frozen own masks."""
from functools import lru_cache
from read_own18 import queries
from evaluate18 import labelled
from pipeline18 import eval_mask
from stats18 import weighted,mean_diag,MODELS
from serialize18 import flatten


@lru_cache(maxsize=18)
def means(branch,block,cut,stop):
    qq=queries(branch,block);ll,_=labelled(qq,stop);rr=weighted([r for r in ll if eval_mask(r,cut,stop)])
    return {m:mean_diag(rr,m)for m in MODELS}


def gain(branch,block,cut,stop,new,base,field):
    m=means(branch,block,cut,stop)
    return flatten({'mean_gain_'+field:m[base]['MSE_'+field]-m[new]['MSE_'+field]})
