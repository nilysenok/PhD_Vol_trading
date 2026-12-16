"""Own raw-RV L_J replay. Pure kernels; caller owns source authorization."""
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, revisions596 as state, repeat601 as xp_kernel
from . import queue815 as grid, queue816 as level, queue819 as contrast
from . import queue796 as fit, queue746 as trainer, state592

H=(1,5,22)


def blocks(year):
    if year not in (2016,2018):raise ValueError('development endpoint only')
    return list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]


def merged(history,prefix,arrays):
    widths=(('s',None),('v',None),('i',None),('z',16 if prefix=='bank16' else 19),
            ('rho',4 if prefix=='bank16' else None))
    for k,(name,width) in enumerate(widths):
        if history:value=np.concatenate([row[k] for row in history])
        elif name in ('s','v'):value=np.empty(0,dtype='datetime64[D]')
        elif name=='i':value=np.empty(0,int)
        else:value=np.empty((0,width)) if width else np.empty(0)
        arrays[prefix+'_'+name]=value


def merged_den(history,prefix,arrays):
    width=4 if prefix=='bank16' else 1
    denominator=np.concatenate([a[0] for a in history]) if history else np.empty((0,width))
    sourceblock=np.concatenate([a[1] for a in history]) if history else np.empty(0,dtype='U8')
    arrays[prefix+'_denominator']=denominator
    arrays[prefix+'_sourceblock']=sourceblock
    arrays[prefix+'_denominator_sha256']=np.array(sha256(
        np.ascontiguousarray(denominator,dtype='<f8').tobytes()).hexdigest())


def export_fit(prefix,rows,ready,arrays):
    arrays[prefix+'_rows']=rows
    if ready is None:
        arrays[prefix+'_active']=np.empty(0,int)
        arrays[prefix+'_beta']=np.empty((0,10 if prefix=='fit16' else 15))
        arrays[prefix+'_gradient']=np.array(0.)
        return
    if prefix=='fit16':
        ids,center,x,data=ready
        design=np.ascontiguousarray(x[:,:,:10]);rho=data[:,:,0]
    else:
        ids,center,scale,x,rho=ready
        design=np.ascontiguousarray(x[:,:,contrast.SETS['L']])
        arrays[prefix+'_scale']=scale
    beta,gradient=fit.solve(design,rho,'J')
    arrays.update({prefix+'_active':ids,prefix+'_center':center,
                   prefix+'_design':design,prefix+'_rho':rho,
                   prefix+'_beta':beta,prefix+'_gradient':np.array(gradient)})


def parameters(panel,names,cut,path):
    prior=[]
    for name in names:
        z=panel[panel.ticker==name]
        take=z.date.to_numpy('datetime64[D]')<cut
        x=z.rv.to_numpy(float)[take].copy()
        if name=='IRAO':x[z.date.to_numpy('datetime64[D]')[take]==state592.BREAK]=np.nan
        prior.append(x)
    stats,pars,rate,_,_=state592.fit(prior)
    return dict(state_stats=stats,state_parameters=pars[:,2],state_rate=rate,
                state_initial=np.stack([a[2][:,0] for a in path]))


def prefix_check(panel,names,s,cut,b,xp,z16,ok16,z19,codes):
    for j in (0,-1):
        short=panel[panel.date<pd.Timestamp(s[j])]
        bb=p.query(short,s[[j]],names)['B']
        xx=xp_kernel.features(state.trajectory(short,names,cut),s[[j]])[1]
        np.testing.assert_array_equal(bb,b[[j]])
        np.testing.assert_array_equal(xx,xp[[j]])
        hist=grid.history(short,names,s[[j]])
        zz,cc=contrast.build(short,names,s[[j]],hist[-1].sum(-1)>=9)
        np.testing.assert_array_equal(zz,z19[[j]])
        np.testing.assert_array_equal(cc,codes[[j]])
        for k in range(3):
            zz,oo=level.transform(hist,bb,xx[:,:,k])
            np.testing.assert_array_equal(zz,z16[k][[j]])
            np.testing.assert_array_equal(oo,ok16[k][[j]])


def replay(frame,tag,year):
    if {'full':2016,'T2019':2018}.get(tag)!=year:raise ValueError('branch endpoint')
    names=sorted(frame.ticker.unique())
    if len(names)!=17:raise ValueError('universe')
    dates=np.sort(frame.loc[frame.date.dt.year>=2015,'date'].unique()).astype('datetime64[D]')
    histories16={h:[] for h in H};histories19={h:[] for h in H}
    denominators16={h:[] for h in H};denominators19={h:[] for h in H}
    for block in blocks(year):
        cut,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        panel=frame[frame.date<=pd.Timestamp(end)]
        s=dates[(dates>=cut)&(dates<=end)]
        b=p.query(panel,s,names)['B']
        path=state.trajectory(panel,names,cut)
        xp=xp_kernel.features(path,s)[1]
        hist=grid.history(panel,names,s)
        z19,codes=contrast.build(panel,names,s,hist[-1].sum(-1)>=9)
        ok19=codes[:,:,30]==1
        transforms=[level.transform(hist,b,xp[:,:,k]) for k in range(3)]
        prefix_check(panel,names,s,cut,b,xp,[a[0] for a in transforms],
                     [a[1] for a in transforms],z19,codes)
        state_arrays=parameters(panel,names,cut,path)
        for k,h in enumerate(H):
            z16,ok16=transforms[k]
            _,rows16,ready16=level.eligible(histories16[h],cut)
            issued16=level.apply(ready16,rows16,z16,ok16,b,xp[:,:,k],names)
            t0=issued16[0]['T0']
            _,rows19,ready19=contrast.eligible(histories19[h],cut)
            issued19=contrast.apply(ready19,rows19,z19,ok19,t0,names)
            lj=issued19[0]['L_J']
            # Target access occurs after immutable forecast issue, never in design.
            y,v=p.labels(panel,s,names,h)
            mask16=trainer.trainmask(names,y,v)&ok16
            mask19=trainer.trainmask(names,y,v)&ok19
            out=dict(tag=np.array(tag),block=np.array(str(block)),h=np.array(h),
                     cut=np.array(cut),end=np.array(end),names=np.array(names),s=s,
                     B=b,XP=xp[:,:,k],O=issued16[0]['O'],R=issued16[0]['R'],
                     T0=t0,L_J=lj,Y=y,v=v,z16=z16,z19=z19,
                     ready16=ok16,ready19=ok19,codes=codes,
                     mask16=mask16,mask19=mask19,**state_arrays)
            merged(histories16[h],'bank16',out);merged(histories19[h],'bank19',out)
            merged_den(denominators16[h],'bank16',out);merged_den(denominators19[h],'bank19',out)
            out['denominator16_columns']=np.array(level.RATIOS)
            export_fit('fit16',rows16,ready16,out);export_fit('fit19',rows19,ready19,out)
            for i,a in enumerate(path):
                out[f'state_dates_{i}']=a[0];out[f'state_path_{i}']=a[2]
            if str(block)!=str(year):
                d,i=np.where(mask16)
                assert ((s[d]<v[mask16])&(v[mask16]<=end)).all()
                histories16[h].append((s[d],v[mask16],i,z16[mask16],
                                       level.matured(y,mask16,xp[:,:,k],issued16)))
                den=np.column_stack([xp[:,:,k][mask16] if name=='XP' else issued16[0][name][mask16]
                                     for name in level.RATIOS])
                denominators16[h].append((den,np.full(len(d),str(block),dtype='U8')))
                d,i=np.where(mask19)
                assert ((s[d]<v[mask19])&(v[mask19]<=end)).all()
                histories19[h].append((s[d],v[mask19],i,z19[mask19],y[mask19]/t0[mask19]))
                denominators19[h].append((t0[mask19,None],np.full(len(d),str(block),dtype='U8')))
            yield f'{tag}_{block}_{h}',out
