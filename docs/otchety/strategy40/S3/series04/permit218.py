"""A single authorized opening session outside H, followed by sell-only holding."""
from unittest.mock import patch
import sys
import numpy as np
from flow4 import s
import live3
from gate189 import restrict
from livecheck3 import market,data


base_compare=live3.compare


def blocked(core,why):
    return (~core[0]&(why!=8)).repeat(9,axis=0)


def compare(n,d,g,core,key,lag):
    def guarded(run,name):
        def simulate(d,g,core,key,lag,module):
            block=~core[0].repeat(9,axis=0)
            decision=getattr(module,name)
            def proposal(d,p,key,s,old,held,fills,code):
                result=decision(d,p,key,s,old,held,fills,code)
                day=block[9*p.day:9*p.day+9]
                day[:,code==8]=False
                return result
            with restrict(block),patch.object(module,name,proposal):
                sim=run(d,g,core,key,lag,module)
            np.testing.assert_array_equal(blocked(core,sim['reasons']),block)
            for x in ('orders','fills'):
                assert not (sim[x][block]>0).any()
            return sim
        return simulate
    with patch.object(live3,'run_first',guarded(live3.run_first,'decide')), \
            patch.object(live3,'run_second',guarded(live3.run_second,'review')):
        return base_compare(n,d,g,core,key,lag)


def setup(stack):
    live3.setup(stack)
    regular=live3.dated148.book
    def book(f,g,signal,key,lag):
        if key in ('H','K0','K1'):
            return regular(f,g,signal,key,lag)
        stamp=(key,tuple(lag))
        block=cache[stamp]
        with restrict(block):
            w,x,details=regular(f,g,signal,key,lag)
        for tag in ('orders','fills'):
            assert not (x[tag][block]>0).any()
        x['blocked']=block
        return w,x,details
    cache={}
    def simulate(n,d,g,core,key,lag):
        sim=compare(n,d,g,core,key,lag)
        cache[(key,tuple(lag))]=blocked(core,sim['reasons'])
        return sim
    stack.enter_context(patch.object(live3,'compare',simulate))
    stack.enter_context(patch.object(live3.dated148,'book',book))


def check(n,d,keys='ABCDEF',cuts=(12,28,63,139)):
    g = data(d)
    rights,events = live3.dated148.schedule(148,d)
    core = rights['C'],events['C']
    block = ~core[0].repeat(9,axis=0)
    for key in keys:
        for lag in ((1,1),(2,1),(1,2),(2,2)):
            result = compare(n,d,g,core,key,lag)
            block=blocked(core,result['reasons'])
            book = result['team'].repeat(9,axis=0)
            with restrict(block):
                for mod in (live3.author70,live3.peer70):
                    ref = mod.execute(g['o'],g['k'],book,live3.dated148.clock(book),*lag)
                    for k,v in ref.items():
                        np.testing.assert_array_equal(result[k],v)
            for i in cuts:
                clip = {k:v[:i+1].copy() for k,v in d.items()}
                for k in ('hh','c','hour_c','hour_o'):
                    clip[k][i] = np.nan
                for k in ('passed','fresh','k','hour_div'):
                    clip[k][i] = 0
                clip['hour_k'][i] = clip['hour_k'][i-1,8]
                rr,ee = live3.dated148.schedule(148,clip)
                cut = rr['C'],ee['C']
                for x,y in zip(cut,core):
                    np.testing.assert_array_equal(x,y[:i+1])
                other = compare(n,clip,data(clip),cut,key,lag)
                for k in ('team','event','reasons'):
                    np.testing.assert_array_equal(result[k][:i+1],other[k])


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
