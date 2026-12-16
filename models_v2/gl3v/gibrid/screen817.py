"""K820. Use K819 dated issues as immutable inputs."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard
from .screen777 import inputs,blocks,cache621
from . import pair591 as p,queue816 as prev,queue817 as r,queue746 as t

DIR=ROOT/'early_817'


def recover():
    base=ROOT/'early_816'
    tables={}
    for name,expected in {
        'ledger':'14c67d1b2f35d28858f5d100e04e4d6833b8a9c77f18612901a7c0b29ed31c42',
        'support':'b453528860495a35e65651e681c70fd307dbe4e8e8a9145079b1f56a7ce918b2',
        'switches':'453af6afc046e76cd9a0fe3c9b17e2aabade95f28fa91735cffcc7ab848e23b1',
        'params':'0bca9d9702641bd45b1c52b2dc145089757379b7932e8b4a44e06a6feec8202f',
        'gate':'7e24ff2bb77611d7f5422574cce9eee92d40b51c7ad7ccb05aab9c6d424da6e5'}.items():
        path=base/(name+'.csv')
        assert sha256(path.read_bytes()).hexdigest()==expected
        tables[name]=pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
    assert tables['gate'].passed.eq(1).all()
    raw=subprocess.check_output([sys.executable,'-W','error','-m','models_v2.gl3v.gibrid.screen816',
                                 '--release','--check','--stream'])
    assert len(raw)==22794960 and len(tables['ledger'])==1998
    assert sha256(raw).hexdigest()=='c55e1c463fcb2be9cefbe7d5a7acf9b25949281b041de0e05d63ec7dcc0027e3'
    pos=0
    book={}
    for row in tables['ledger'].itertuples():
        size=row.days*17*8
        data=raw[pos:pos+size]
        pos+=size
        assert sha256(data).hexdigest()==row.sha256
        key=(row.branch,row.block,row.h)
        group=book.setdefault(key,{})
        assert row.rule not in group
        group[row.rule]=np.frombuffer(data,dtype='<f8').reshape(row.days,17)
    assert pos==len(raw) and len(book)==54
    keys=['branch','block','h']
    return book,{k:tables[k].set_index(keys).sort_index() for k in ('support','params','switches')}


def collect(tag,yr,book,refs):
    panel,names,dates,_,_=inputs(tag,yr)
    old={h:[] for h in (1,5,22)}
    for block in blocks(yr):
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        frame=panel[panel.date<=pd.Timestamp(end)]
        s=dates[(dates>=start)&(dates<=end)]
        hist=prev.grid.history(frame,names,s)
        for h,history in old.items():
            key=(tag,str(block),h)
            a=book[key]
            b,x=a['B'],a['XP']
            z,ok=prev.transform(hist,b,x)
            support=refs['support'].loc[key]
            code=prev.grid.measure(hist,b,x)
            assert sha256(code.tobytes()).hexdigest()==support.sha256
            for i in (0,-1):
                prefix=prev.grid.history(frame[frame.date<pd.Timestamp(s[i])],names,s[[i]])
                probe,good=prev.transform(prefix,b[[i]],x[[i]])
                np.testing.assert_array_equal(probe,z[[i]])
                np.testing.assert_array_equal(good,ok[[i]])
            y,v=p.labels(frame,s,names,h)
            mask=t.trainmask(names,y,v)&ok
            d,j=np.where(mask)
            assert np.all((s[d]<v[mask])&(v[mask]<=end))
            if str(block)!=str(yr):
                history.append((s[d],v[mask],j,z[mask],prev.matured(y,mask,x,(a,))))
                continue
            info,rows,state=prev.eligible(history,start)
            assert state is not None
            for k,value in info.items():
                assert value==support[k]
            ids,mu,design,ratios=state
            np.testing.assert_array_equal(ids,np.arange(17))
            _,target,ident,allz,_=map(np.concatenate,zip(*history))
            for i in ids:
                np.testing.assert_allclose(mu[i],allz[ident==i].mean(0),atol=1.e-14)
            yield key,names,y,a,rows,design,ratios,[target[ident==i] for i in ids]


def study(key,names,y,a,rows,design,ratios,dates,refs):
    tag,block,h=key
    params=refs['params'].loc[[key]].set_index(['rule','ticker'])
    switches=refs['switches'].loc[[key]].set_index('rule')
    for col,(channel,parent) in enumerate(prev.PARENT.items()):
        rule=channel+'_J'
        meta=dict(branch=tag,block=block,h=h,rule=rule)
        g=params.loc[rule].loc[names]
        np.testing.assert_array_equal(rows,g.rows.to_numpy())
        k=10+2*col
        local,energies=[],[]
        for i,name in enumerate(names):
            x=design[i,:rows[i]]
            basis=x[:,[*range(prev.WIDTH[parent]),k+1]]
            fit,energy=r.training(dates[i],x[:,k],basis,ratios[i,:rows[i],col+1],
                                  g.slope.iloc[i],g.slope.mean())
            energies.append(energy)
            take=y[:,i]>0
            stats=r.outcome(y[take,i],*[a[t][take,i] for t in
                ('B','XP',parent,rule,'Z'+parent,'Z'+rule)])
            local.append(dict(**meta,ticker=name,**fit,**stats))
        panel=r.combine(local,np.concatenate(dates),np.concatenate(energies))
        row=switches.loc['Z'+rule]
        for field in ('toB','toX','gainB','gainX'):
            assert abs(panel[field]-row[field])<=1.e-11
        yield local,dict(**meta,**panel)


def run(check):
    guard(816,check,817)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue817.py'],check=True)
    book,refs=recover()
    personal,panel=[],[]
    for tag,yr in cache621.ENDS.items():
        for args in collect(tag,yr,book,refs):
            for rows,item in study(*args,refs):
                personal.extend(rows)
                panel.append(item)
    assert len(personal)==306 and len(panel)==18
    DIR.mkdir(exist_ok=True)
    for k,data in [('personal',personal),('panel',panel)]:
        path=DIR/(k+'.csv')
        table=pd.DataFrame(data)
        assert np.isfinite(table.select_dtypes('number')).all().all()
        contents=table.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:
                f.write(contents)
        print(k,len(data),sha256(contents).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
