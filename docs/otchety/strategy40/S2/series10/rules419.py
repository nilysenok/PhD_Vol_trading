"""Ex ante classification with a recovery check only after a filled buy."""
import numpy as np
from series07.orders import install,source,coverage
from series07.rules333 import changes
from .fx import obtain
from .rules418 import partition,sums,removed
from .listings import MAIN,BOOKS419 as BOOKS,BANDS419 as BANDS,PAIRS419 as CONTRASTS
from .leaders import calendar,select,decide,panel_fields

MATCH=False
GROUPS=[tuple(BOOKS)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def setup(p,src,h,peers):
    accept={k:src.signal.copy() for k in BOOKS}
    p.early_check={k:np.full(src.signal.shape,-1,int) for k in 'CVNY'}
    p.band={lag:np.full(src.signal.shape,'',dtype='U10') for lag in (0,1)}
    p.leader=np.full(src.signal.shape,-1,int)
    for i,j in zip(*np.where(src.signal)):
        peer=select(p,peers,i,j,h[i,j])
        if peer is not None:
            l,w=peer[:2]
            p.leader[i,j]=l
            accept['U'][i,j]=peer[2]<0
            if peer[2]<0:
                p.early_check['V'][i,j]=l
        for lag,keys in enumerate(('ABC','LMN')):
            band,values=decide(p,i,j,peer,lag)
            p.band[lag][i,j]=band
            accept[keys[0]][i,j],accept[keys[1]][i,j]=values[:2]
            if values[2]:
                p.early_check[keys[2]][i,j]=peer[0]
            if not lag:
                accept['W'][i,j],accept['X'][i,j]=values[3:5]
                if values[5]:
                    p.early_check['Y'][i,j]=peer[1]
    result=install(p,src,dict.fromkeys(BOOKS,h),accept)
    p.execute=execute
    return result


def execute(p,key,i,j,opening,q,paid,cfg,limit):
    if key not in p.early_check:
        return limit
    a=p.early_check[key][i,j]
    if a<0:
        return limit
    h=p.entries[key][i,j]
    assert h+cfg.delay<h+5 and q>0
    same=p.close[i,j,h+5]<p.open[i,j,h-3]
    back=p.close[i,a,h+5]>=p.open[i,a,h-3]
    return 62 if same and back else limit


def rules(p):
    return setup(p,*source(p),calendar(p))


def measured(p,x,active):
    n=np.zeros((2,2),int)
    cash=np.zeros((2,2))
    for r in x[(x['q']>0)&active]:
        i,j=p.first+r['day'],r['j']
        a=p.leader[i,j]
        side=int(r['day']>=p.split)
        n[side,0]+=1
        h,t=divmod(int(r['sell']),54)
        before=p.open[i,a,r['buy']]
        after=p.open[i+h,a,t]
        if np.isfinite(before+after):
            n[side,1]+=1
            cash[side]+=[r['net'],r['net']-r['debit']*(after/before-1)]
    return dict(observed=n,own_common=cash[:,0]/100,over_leader=cash[:,1]/100)


def detail(p,b,arr,cfg):
    extra={}
    y=b['T']
    i,j=y['day']+p.first,y['j']
    for k,x in b.items():
        assert np.array_equal(i,x['day']+p.first) and np.array_equal(j,x['j'])
        assert not np.any((x['q']>0)&(y['q']==0))
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        if k not in 'ABCLMNWXY':
            continue
        lag=int(k in 'LMN')
        band=p.band[lag][i,j]
        src=p.fx[lag][0][i]
        assigned=np.isin(band,BANDS[3:])
        assert np.array_equal(x[~assigned],y[~assigned])
        active=(y['q']>0)&assigned
        changed=active&((x['q']==0)|(x['sell']!=y['sell']))
        def distinct(mask):
            return [len(np.unique(src[mask&t])) for t in (y['day']<p.split,y['day']>=p.split)]
        v['updates']=distinct(active)
        v['switches']=distinct(changed)
        v['bands']={name:partition(p,x,y,band==name) for name in BANDS}
        assert sum(sum(m['n']) for m in v['bands'].values())==len(y)
        if k not in 'ABC':
            continue
        v.update(measured(p,x,assigned))
        v['exposure']=[]
        for section in (slice(None,p.split),slice(p.split,None)):
            left,right=[arr[key]['exp'][section].sum() for key in (k,'T')]
            nx,ny=[arr[key]['net'][section].sum()/100 for key in (k,'T')]
            v['exposure'].append(min(left,right)*(nx/left-ny/right) if min(left,right)>0 else None)
        left,right=arr[k]['net'],arr['T']['net']
        v.update(minus3=removed(left,p.split),minus3delta=removed(left-right,p.split),
                 joint_loss=sums(np.minimum((-left).clip(min=0),(-right).clip(min=0)),p.split),
                 loss=sums((-left).clip(min=0),p.split),
                 active_both=(arr[k]['active']&arr['T']['active']).sum(),screen_ok=p.screen_ok)
    for a,d in CONTRASTS:
        v=extra[a]
        t=v['vs_'+d]=changes(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=t['scaled']
            assert np.array_equal(t['size'],[0.,0.])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=k=='B' or min(t['vs_V' if k=='C' else 'vs_U']['daily'])>0,
                own=min(t['own_common'])>0,relative=min(t['over_leader'])>0,
                outside=min(t['vs_'+dict(A='W',B='X',C='Y')[k]]['daily'])>0,
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')),
                term=k!='C' or min(t['vs_T']['term'])>0)


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10 and
            all(n>=20 and n>=.95*count for count,n in t['observed']))
