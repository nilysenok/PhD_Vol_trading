"""Проверка всех полей по независимым оценкам и контракту R1_FILES."""
import hashlib
import itertools
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import stats
import geometry as g

OUT=g.DOC/'g006/reserve/r1'
CACHE=g.ROOT/'data/regen/gl3v_gibrid/g006/r1'
TOL=1e-10
@lru_cache(None)
def csv(name):
    return pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')

def same(x,y,tol=TOL):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0,equal_nan=True)


def checktable(name,rows,keys,fields=()):
    got=csv(name).set_index(keys).sort_index()
    want=pd.DataFrame(rows,columns=keys+list(fields)).set_index(keys).sort_index()
    assert got.index.is_unique and got.index.equals(want.index),name
    for col in fields:
        if col in ['cluster','first','digest','family','size','dates','n','persistent']:
            pd.testing.assert_series_equal(got[col],want[col],check_dtype=False,check_exact=True)
        else:
            same(got[col],want[col])


def slices(p,F,b,j,h,dr,fr,fnames,w):
    y=p.rv.to_numpy()
    base=p[g.BASE].to_numpy()
    high=y>F.max(axis=1)
    low=y<F.min(axis=1)
    half=np.where(p.date.dt.month<=6,'H1','H2')
    state=p.state.to_numpy(int)
    cross=np.array([f'{k}_{s}' for k,s in zip(half,state)])
    side=np.where(y>base,'up',np.where(y<base,'down','same'))
    burst=y/base>=4
    count=pd.Series(burst).groupby(p.tp).transform('sum').to_numpy()
    shock=np.select([~burst,count==1,count<=5],['rest','single','few'],'many')
    sets=[('half',half,['H1','H2']),('state',state,range(8)),
          ('cross',cross,[f'H{i}_{s}' for i in [1,2] for s in range(8)]),
          ('side',side,['up','down','same']),('shock',shock,['single','few','many','rest'])]
    groups={}
    cells={}
    for axis,tags,values in sets:
        for label in values:
            mask=tags==label
            n=mask.sum()
            dates=p.loc[mask,'date'].nunique()
            mass=w[mask].sum()
            data=[np.sum(w[mask]*t[mask]) for t in (b,h,j,low,high)]
            groups[axis,str(label)]=(n,dates,mass,*data[:3],data[3]/mass,data[4]/mass) if n else (0,0,0.,*[np.nan]*5)
            if axis=='cross':
                ratios,delta=[np.average(t[mask],axis=0,weights=w[mask]) if n else np.full(len(fnames),np.nan)
                              for t in (fr,dr)]
                cells[label]=(n,dates,ratios,delta)
    families=[]
    gains=[]
    for s in range(8):
        tags=[f'H{i}_{s}' for i in [1,2]]
        valid=all(cells[t][1]>=22 for t in tags)
        if valid:
            gains.append([(groups['cross',t][3]-groups['cross',t][5])/groups['cross',t][2] for t in tags])
        for i,k in enumerate(fnames):
            flag=int(all(cells[t][2][i]>1 for t in tags)) if valid else np.nan
            for t in tags:
                n,d,r,z=cells[t]
                families.append([k,t[:2],s,n,d,r[i],z[i],flag])
    rho=np.nan
    if len(gains)>=3 and np.ptp(gains,axis=0).min()>0:
        rho=stats.spearmanr(np.array(gains),axis=0).statistic
    return [[*k,*v] for k,v in groups.items()],families,rho


def tests_outcomes(p,F,family,w):
    D,b,j,h,jr,dr,fr=g.losses(p,F,family)
    old=pd.read_csv(g.DOC/'krug_501/REZ.csv').query("h==22 and period=='T2019' and pravilo=='LB501_POOL'")
    same(np.sum(h*w),old.m17.item())
    gain,sub,const=g.family_stats(jr,dr,w)
    corr=np.full(gain.shape,np.nan)
    corr[np.ix_(~const,~const)]=sub
    labels=np.unique(family)
    pairs=[]
    for i,k in itertools.combinations(range(len(labels)),2):
        pairs.append([labels[i],labels[k],corr[i,k],gain[i,k]])
    close=gain[np.triu(corr>=.95,1)]
    maxgain=close.max() if close.size else np.nan
    groups,families,rho=slices(p,F,b,j,h,dr,fr,labels,w)
    limit=sum(a[5] if a[1]=='rest' else a[6] for a in groups if a[0]=='shock')
    assert round(limit,6)==0.314129 and limit>.310
    print('Bound at fixed rest',limit,flush=True)
    checktable('groups',groups,['axis','key'],['n','dates','mass','B','H','J','below','above'])
    checktable('families',families,['family','half','state'],['n','dates','ratio','delta','persistent'])
    checktable('pairs',pairs,['left','right'],['corr','gain'])
    print('PASS 501, groups, families, pairs',flush=True)
    return D,maxgain,rho


def check_spectrum(label,kind,y,basis,need):
    period,subset,matrix=label
    key=(*label,kind)
    e,r,v=g.spectral(y,need)
    spectrum=csv('spectrum').set_index(['period','subset','matrix','kind','k']).sort_index()
    z=spectrum.loc[key]
    np.testing.assert_array_equal(z.index,np.arange(1,len(e)+1))
    same(z.value,e,1e-9*e[0] if len(e) else 0)
    rank=csv('rank').set_index(['period','subset','matrix','kind']).loc[key]
    k=r[2]
    space=np.sum(e>=e[k-1]-1e-10*e[0]) if k else 0
    assert (rank.p,rank.k90,rank.space)==(y.shape[1],k,space)
    same([rank.trace,rank.entropy,rank.participation],[e.sum(),r[0],r[1]])
    if need:
        assert basis.shape==v.shape
        same(g.gram(basis),np.eye(space))
        a=g.gram(v.T)
        b=g.gram(basis.T)
        same(a,b,1e-8)
        cov=g.gram(y)
        same(np.einsum('ij,jk->ik',cov,b),np.einsum('ij,jk->ik',b,cov),1e-9*e[0])
        same((cov*b).sum(),e[:space].sum(),1e-9*e[0])
    elif kind=='C':
        assert basis.shape==(len(e),0)
    return v,r[1]/y.shape[1] if y.shape[1] else np.nan


def run():
    assert __debug__ and g.APPROVED
    p,F,meta=g.read()
    names=meta.pravilo.to_numpy()
    family=meta.family.to_numpy()
    assert list(dict.fromkeys(family))==sorted(set(family))
    w=g.weights(p)
    X=np.log(F/p[g.BASE].to_numpy()[:,None])
    groups,near=g.equiv(F,X)
    first=np.array([v[0] for v in groups.values()])
    rows=[]
    for digest,cols in groups.items():
        for i in cols:
            rows.append([meta.n[i],names[i],family[i],digest,names[cols[0]]])
    checktable('roster',rows,['n','pravilo'],['family','digest','first'])
    checktable('close',[[names[i],names[j]] for i,j in near],['left','right'])
    print('PASS roster, SHA501 chain and equivalence',flush=True)
    D,gain,rho=tests_outcomes(p,F,family,w)
    constants,clusters,transfers=[],[],[]
    half=(p.date.dt.month<=6).to_numpy()
    nrank=nspec=0
    expected=set()
    for matrix in ['F','E','X','D']:
        a={'F':F,'X':X,'D':D}.get(matrix)
        if matrix=='E':
            a=p.rv.to_numpy()[:,None]-F
        need=matrix in ('X','D')
        obs=[('all','all',np.ones(len(w),bool),np.arange(len(names)))]
        if need:
            obs.extend([('all','unique',obs[0][2],first),('H1','all',half,obs[0][3]),
                        ('H2','all',~half,obs[0][3])])
        for period,subset,mask,cols in obs:
            label=(period,subset,matrix)
            cache=CACHE/('_'.join(label)+'.npz')
            expected.add(cache.name)
            with np.load(cache,allow_pickle=False) as z:
                assert set(z.files)=={'names','basis','active','upper'}
                np.testing.assert_array_equal(z['names'],names[cols])
                local=w[mask]/w[mask].sum()
                y,r,c=g.design(a[np.ix_(mask,cols)],local)
                constants.extend([*label,n] for n in names[cols][c])
                v,unused=check_spectrum(label,'C',y,z['basis'],need)
                nrank+=1
                nspec+=y.shape[1]
                if period=='all':
                    active=names[cols][~c]
                    np.testing.assert_array_equal(z['active'],active)
                    R=g.gram(r)
                    same(z['upper'],R[np.triu_indices(len(active),1)])
                    if need:
                        for group in g.clusters(R):
                            for j in group:
                                clusters.append([subset,matrix,active[j],active[group[0]],len(group)])
                    _,ratio=check_spectrum(label,'R',r,None,False)
                    nrank+=1
                    nspec+=r.shape[1]
                    if matrix=='X' and subset=='all':
                        dim=ratio
                else:
                    assert not z['active'].size and not z['upper'].size
                    if period=='H1':
                        v1=v
                    else:
                        transfers.append([matrix,g.transfer(v1,y)])
            print('PASS',label,'SVD',flush=True)
    assert len(csv('spectrum'))==nspec and len(csv('rank'))==nrank
    checktable('clusters',clusters,['subset','matrix','pravilo'],['cluster','size'])
    checktable('constants',constants,['period','subset','matrix','pravilo'])
    checktable('transfer',transfers,['matrix'],['fraction'])
    reg=csv('registry').sort_values('id')
    assert reg.id.tolist()==['R1_G1','R1_G2','R1_G3']
    assert reg.statistic.tolist()==['dimension','gain','rho']
    assert reg.period.eq('T2019').all() and reg.h.eq(22).all()
    same(reg.value,[dim,gain,rho])
    assert reg.loc[reg.value.isna(),'reason'].notna().all()
    expected.update(x+'.csv' for x in ['roster','close','rank','spectrum','constants','clusters',
                    'transfer','groups','families','pairs','registry'])
    for row in csv('manifest').itertuples():
        name=g.Path(row.file).name
        expected.remove(name)
        if name.endswith('.npz'):
            file=CACHE/name
            with np.load(file,allow_pickle=False) as z:
                n=sum(len(v) for v in z.values())
                cells=sum(v.size for v in z.values())
        else:
            file=OUT/name
            frame=csv(file.stem)
            n,cells=len(frame),frame.size
        assert hashlib.sha256(file.read_bytes()).hexdigest()==row.sha256
        assert (n,cells)==(row.rows,row.cells)
    assert not expected
    print('PASS clusters, constants, transfer, R1_G1/2/3, manifests',flush=True)


if __name__=='__main__':
    run()
