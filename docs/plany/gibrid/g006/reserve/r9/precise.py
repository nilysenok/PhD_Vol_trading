"""Numerical second pass for extreme certificates, 50-digit logs, paired sums."""
import ctypes as ct
from decimal import Decimal as D, localcontext
import numpy as np
from pathlib import Path
import tempfile
import subprocess
import os
from model import blocks

HERE=Path(__file__).resolve().parent

def compile_dd():
    with tempfile.TemporaryDirectory(dir=HERE,prefix='r9build') as temp:
        dest=Path(temp)/'r9dd.dylib'
        subprocess.run(['/usr/bin/clang','-O3','-ffp-contract=off','-fno-fast-math',
                        '-dynamiclib','-fno-modules',str(HERE/'r9dd.c'),'-o',str(dest)],
                       env=dict(os.environ,TMPDIR=temp),check=True)
        lib=ct.CDLL(str(dest))
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.check.restype=None
    lib.check.argtypes=[ct.c_int,ct.c_int,ct.c_double]+[arr]*9
    lib.sample.argtypes=[ct.c_double,arr]
    lib.sample.restype=None
    return lib


def dd(x):
    return D(float(x[0]))+D(float(x[1]))


def verify(lib,L,mins,cert,k,target):
    with localcontext() as ctx:
        ctx.prec=50
        ln2=D(2).ln()
        s=D(float(cert['s'][k]))
        counts=list(map(int,cert['counts']))
        loss=info=dual=max_lhs=D(0)
        qerror=prob_error=D(0)
        for i,part in enumerate(blocks(counts)):
            A=L[part]
            n,m=A.shape
            q=cert['q'][k,i]
            a=cert['loga'][k,part]
            z=np.zeros((n,2))
            marg,lhs,buf=np.zeros((3,m,2))
            excess=np.zeros(2)
            lib.check(n,m,float(s),A,mins[part],q,a,buf,z,marg,lhs,excess)
            norm=[dd(pair) for pair in z]
            jp=[dd(pair)/n for pair in marg]
            rhs=[dd(pair)/n for pair in lhs]
            prior=[D(float(x)) for x in q]
            qerror=max(qerror,abs(sum(prior)-1))
            prob_error=max(prob_error,abs(sum(jp)-1))
            max_lhs=max(max_lhs,max(rhs))
            if min(norm)<=0 or min(jp)<0 or min(prior)<=0 or min(rhs)<0:
                raise ArithmeticError('positive arrays')
            if max_lhs>1-D('1e-10') or prob_error>D('1e-24') or qerror>D('1e-12'):
                raise ArithmeticError('precision')
            # I = -s E(L-min L) - E log2 Z - sum qprime log2(qprime/q).
            mean_excess=dd(excess)/n
            logz=sum(x.ln() for x in norm)/n
            relative=sum(x*(x/y).ln() for x,y in zip(jp,prior) if x)
            info+=(-s*mean_excess-(logz+relative)/ln2)/len(counts)
            loss+=(mean_excess+sum(D(float(x)) for x in mins[part])/n)/len(counts)
            dual+=sum(D(float(x)) for x in a)/(n*len(counts))
        return dict(step=k,s=s,loss=loss,info=info,dual=dual-s*D(str(target)),
                    max_lhs=max_lhs,max_q_error=qerror,max_P_error=prob_error)
