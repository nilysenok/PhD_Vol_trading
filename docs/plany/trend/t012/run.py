from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'t011'))
"""One fixed development triplet per reviewed round. No MAIN path."""
import importlib
import json
import sys
import subprocess
from control import Fixed, evaluate, T, np, pd
from accept import sha
from metrics import analyze
from history import compare


def main(n):
    assert 60<=n<=69
    d=HERE/f'R{n}'
    assert (d/'review.md').stat().st_size>100 and (d/'before.md').is_file()
    if n>60: assert (HERE/f'R{n-1}/after.md').is_file()
    subprocess.run(['git','ls-files','--error-unmatch',str(d/'review.md'),str(d/'before.md')],check=True)
    subprocess.run(['git','diff','--exit-code','HEAD','--',str(d/'review.md'),str(d/'before.md')],check=True)
    mod=importlib.import_module('rule'+str(n))
    fn=getattr(mod,'r'+str(n))
    if (d/'result.json').exists():raise FileExistsError(d)
    f=Fixed()
    s4=f.s4.copy(deep=True)
    ans={}
    for k in 'ABC':
        key=str(n)+k
        pos,detail=fn(f,k)
        w,nxt,q=evaluate(f.m,pos)
        assert f.s4.equals(s4)
        file=d/(key+'.parquet')
        q.to_parquet(file,index=False)
        np.savez_compressed(d/(key+'.npz'),**pos)
        r=analyze(f,w,nxt,pos)
        r['detail']=detail
        r['sha256']=sha(file)
        r['u6']=compare(q)
        if r['u6']['blocked']:r['fail'].append('U6')
        ans[key]=r
        c=r['metrics']
        print(key,*(round(v,5) if v is not None else 'n/a' for v in [c['full'][s] for s in ('sharpe','ret','dd','wr')]+[c[h]['dr'] for h in ('h1','h2')]+[r['gate']['q3']]),r['fail'],detail,flush=True)
    (d/'result.json').write_text(json.dumps(ans,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')


if __name__=='__main__':main(int(sys.argv[1]))
