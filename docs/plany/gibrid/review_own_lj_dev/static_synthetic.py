"""Independent synthetic chronology/teacher audit. No historical reads."""
from unittest.mock import patch
import numpy as np
import pandas as pd


def main():
    from models_v2.gl3v.gibrid import own_lj_core as c
    axis=pd.bdate_range('2014-12-01','2016-12-31').to_numpy('datetime64[D]')
    names=[f'N{i:02}' for i in range(17)]
    frame=pd.DataFrame([dict(ticker=name,date=pd.Timestamp(day),rv=1.+i*.01+k*.001,jump=.1)
                        for i,name in enumerate(names) for k,day in enumerate(axis)])
    def trajectory(panel,names,cut):
        return [(np.empty(0,dtype='datetime64[D]'),None,np.zeros((5,1)),float(cut.astype('i8')))]
    def xp(path,s):
        a=np.array([2.,3.,5.])*(1+path[0][3]/100000)
        return np.ones((len(s),17),bool),np.broadcast_to(a,(len(s),17,3)).copy()
    def build(panel,names,s,ready):
        codes=np.zeros((len(s),17,31),int);codes[:,:,30]=1
        return np.zeros((len(s),17,19)),codes
    def level_issue(ready,rows,z,ok,b,xp,names):
        return dict(O=xp*2,T0=xp*3,R=xp*4),[]
    def contrast_issue(ready,rows,z,ok,t0,names):return dict(L_J=t0*1.1),[],[]
    def eligibility(history,cut):
        info=c.trainer.support(history,cut)
        return info,np.zeros(17,int),None
    with patch.object(c.p,'query',side_effect=lambda panel,s,names:dict(B=np.ones((len(s),17)))), \
         patch.object(c.state,'trajectory',side_effect=trajectory), \
         patch.object(c.xp_kernel,'features',side_effect=xp), \
         patch.object(c.grid,'history',side_effect=lambda panel,names,s:[np.ones((len(s),17,16),bool)]), \
         patch.object(c.contrast,'build',side_effect=build), \
         patch.object(c.level,'transform',side_effect=lambda hist,b,xp:(np.zeros((*b.shape,16)),np.ones_like(b,bool))), \
         patch.object(c.level,'eligible',side_effect=eligibility), \
         patch.object(c.contrast,'eligible',side_effect=eligibility), \
         patch.object(c.level,'apply',side_effect=level_issue), \
         patch.object(c.contrast,'apply',side_effect=contrast_issue), \
         patch.object(c,'prefix_check'),patch.object(c,'parameters',return_value={}):
        exports=list(c.replay(frame,'full',2016))
    assert len(exports)==15
    prior={h:[] for h in c.H}
    for key,a in exports:
        h=int(a['h']);cut=a['cut'];end=a['end']
        for prefix,den_names in [('bank16',('XP','O','T0','R')),('bank19',('T0',))]:
            expected=[]
            for old in prior[h]:
                own_axis=axis
                pos=np.searchsorted(own_axis,old['s'])
                good=pos+h<len(own_axis)
                valid=np.zeros(len(pos),bool);valid[good]=own_axis[pos[good]+h]<=old['end']
                d,i=np.where(np.broadcast_to(valid[:,None],(len(valid),17)))
                den=np.column_stack([old[name][d,i] for name in den_names])
                target=own_axis[pos[d]+h]
                y=1+i*.01+(pos[d]+h)*.001
                expected.append((old['s'][d],target,i,den,y,np.full(len(d),old['block'].item())))
            if expected:
                s,v,i,den,y,block=map(np.concatenate,zip(*expected))
                np.testing.assert_array_equal(a[prefix+'_s'],s)
                np.testing.assert_array_equal(a[prefix+'_v'],v)
                np.testing.assert_array_equal(a[prefix+'_i'],i)
                np.testing.assert_array_equal(a[prefix+'_denominator'],den)
                np.testing.assert_array_equal(a[prefix+'_sourceblock'],block)
                rho=y[:,None]/den if prefix=='bank16' else y/den[:,0]
                np.testing.assert_allclose(a[prefix+'_rho'],rho,rtol=0,atol=1e-14)
                assert np.all((s<v)&(v<cut))
            else:assert len(a[prefix+'_s'])==0
        if 'Q' in a['block'].item():prior[h].append(a)
    # No repeated post-issue fit overwrites old denominators; per-block anchors differ.
    assert exports[0][1]['XP'][0,0]!=exports[3][1]['XP'][0,0]
    print('PASS: independent synthetic permanent cross-quarter discard, immutable horizon-specific teachers, bank clocks, external-year no append')

if __name__=='__main__':main()
