"""K784. Synchronous diagnostics on the immutable K783 pairing."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from .screen777 import inputs
from . import cache621,queue780 as prev,queue781 as r

DIR=ROOT/'early_781'


def branch(tag,yr,out):
    frame,names,dates,rv,issue=inputs(tag,yr)
    folder=ROOT/'early_780'
    files=[]
    for stem,expected in [
        ('clock','6470c28f03905714284fd20fe97b02917e668b5a568a0f30301c44a38e7ce569'),
        ('moment','c9354aa6700b00956b976a85326ab3926ecd915be1838907af2b69de884cc21b')]:
        file=folder/(stem+'.csv')
        assert sha256(file.read_bytes()).hexdigest()==expected
        table=pd.read_csv(file,dtype=str)
        files.append(table[table.branch==tag])
    clock,moment=files
    for j,h in enumerate((1,5,22),1):
        xp=issue[:,:,j]
        z=prev.receipts(dates,names,rv,xp,h)
        code=sha256(z.tobytes()).hexdigest()
        for period in blocks(yr):
            block=str(period)
            start,end=np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
            s=np.flatnonzero((dates>=start)&(dates<=end))
            info=clock[(clock.h==str(h))&(clock.block==block)].iloc[0]
            assert code==info.sha256
            for t in (s[0],s[-1]):
                np.testing.assert_array_equal(prev.receipts(dates[:t],names,rv[:t],xp[:t],h),z[:t])
            a,t,c=prev.eligible(z[:s[-1]+1],s,h)
            assert [len(v) for v in (a,t,c)]==list(map(int,info[['A','B','C']]))
            d=t-h-1
            assert np.all((d>=0)&(d<t-h)&(t<=s[-1]))
            x,y=z[d,:,1],z[t,:,1]
            m=x.astype(object).T@y.astype(object)
            w=moment[(moment.h==str(h))&(moment.block==block)]
            assert {a.channel:int(a.b1) for a in w.itertuples()}==dict(
                P=m.sum(),Q=17*m.trace()-m.sum(),D=17*m.trace())
            key=dict(branch=tag,block=block,h=h)
            main,details=r.calculate(x,y,d,t,names)
            for name,rows in zip(['main','names'],[main,details]):
                out[name].extend(dict(**key,**line) for line in rows)
            check=pd.DataFrame(details).groupby('channel').TJ.sum()
            assert all(a['TJ']==check[a['channel']] for a in main)
        print(tag,h,flush=True)


def gates(table):
    for (tag,h,k),df in table.groupby(['branch','h','channel']):
        q=df.block.str.contains('Q')
        row=dict(branch=tag,h=h,channel=k)
        for name in ('R','C','Z'):
            vec=df[name].map(r.sign)
            outer=vec[~q].item()
            num=(vec[q]==outer).sum() if outer else 0
            row.update({name+'_count':num,name+'_outer':outer,name:outer if num*4>=q.sum()*3 else 0})
        yield row


def run(check):
    guard(781,check,780)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',
        'tests/gl3v_gibrid/test_queue780.py','tests/gl3v_gibrid/test_queue781.py'],check=True)
    out=dict(main=[],names=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,out)
    data={k:pd.DataFrame(v) for k,v in out.items()}
    for a in data.values():
        sub=a.loc[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(sub.drop_duplicates())*2==len(sub)
    data['gate']=pd.DataFrame(gates(data['main']))
    assert [len(x) for x in data.values()]==[1026,16524,114]
    DIR.mkdir(exist_ok=True)
    for k,a in data.items():
        payload=a.to_csv(index=False).encode()
        dst=DIR/(k+'.csv')
        if check:
            assert dst.read_bytes()==payload
        else:
            with dst.open('xb') as f:
                f.write(payload)
        print(k,len(a),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
