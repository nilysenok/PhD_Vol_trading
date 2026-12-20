"""One fixed adverse move and three ex ante uses of an earlier external update."""
import numpy as np
from series07.orders import install,source,coverage
from series07.rules333 import changes
from .fx import category,obtain
from .registry import BOOKS,BANDS,MAIN,CONTRASTS

MATCH=False
GROUPS=[tuple(BOOKS)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def decision(p,src,slot):
    accept={k:src.signal.copy() for k in BOOKS}
    p.negative={}
    p.category={}
    for lag,keys in enumerate(('AB','LM')):
        ids,age,f,beta=p.fx[lag]
        band=p.category[lag]=np.full(src.signal.shape,'',dtype='U10')
        neg=p.negative[lag]=np.zeros_like(src.signal)
        for i,j in zip(*np.where(src.signal)):
            state,neg[i,j]=category(src.shock[i,j],f[i],beta[i,j])
            band[i,j]=state
            if state in ('no_beta','no_update'):
                continue
            accept[keys[0]][i,j]=state=='support'
            accept[keys[1]][i,j]=state!='full'
            if lag==0:
                accept['U'][i,j]=beta[i,j]>0
        assert np.all(accept[keys[0]]<=accept[keys[1]]) and np.all(accept[keys[1]]<=accept['T'])
    p.execute=execute
    return install(p,src,dict.fromkeys(BOOKS,slot),accept)


def execute(p,key,i,j,opening,q,paid,cfg,limit):
    early=key=='V' or (key in 'CN' and p.negative[int(key=='N')][i,j])
    return 62 if early else limit


def rules(p):
    return decision(p,*source(p))


def partition(p,a,b,selection):
    def halves(values):
        return [values[m&selection].sum() for m in (a['day']<p.split,a['day']>=p.split)]
    good=(a['q']>0)&(b['q']>0)
    sold=good&(a['sell']!=b['sell'])
    left=(a['q']>0)&~good
    right=(b['q']>0)&~good
    assert np.array_equal(a['buy'],b['buy']) and np.array_equal(a['o'][good],b['o'][good])
    assert np.array_equal(a['q'][good],b['q'][good])
    def cash(v):
        return np.array(halves(v))/100
    return dict(n=halves(np.ones(len(a),int)),eligible=halves(b['q']>0),net=cash(b['net']),
                common=halves(good),shares=halves(np.minimum(a['q'],b['q'])),
                moved=halves(sold),term=cash((a['net']-b['net'])*good),size=[0.,0.],
                added=halves(left),extra=cash(a['net']*left),lost=halves(right),missed=cash(b['net']*right))


def sums(v,split):
    return [t.sum()/100 for t in np.split(v,[split])]


def removed(x,split):
    daily=x.sum(1)
    trimmed=daily.copy()
    trimmed[np.argsort(-daily,kind='stable')[:3]]=0
    return sums(trimmed,split)


def detail(p,b,arr,cfg):
    extra={}
    y=b['T']
    i,j=y['day']+p.first,y['j']
    for k,x in b.items():
        assert np.array_equal(i,x['day']+p.first) and np.array_equal(j,x['j'])
        assert not np.any((x['q']>0)&(y['q']==0))
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        if k in 'ABC':
            v['exposure']=[]
            for section in (slice(None,p.split),slice(p.split,None)):
                left,right=[arr[key]['exp'][section].sum() for key in (k,'T')]
                nx,ny=[arr[key]['net'][section].sum()/100 for key in (k,'T')]
                v['exposure'].append(min(left,right)*(nx/left-ny/right) if min(left,right)>0 else None)
            v.update(minus3=removed(arr[k]['net'],p.split),
                     minus3delta=removed(arr[k]['net']-arr['T']['net'],p.split))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        names=p.category[lag][i,j]
        src=p.fx[lag][0][i]
        active=(y['q']>0)&np.isin(names,BANDS[:3])
        changed=active&((x['q']==0)|(x['sell']!=y['sell']))
        def distinct(mask):
            return [len(np.unique(src[mask&t])) for t in (y['day']<p.split,y['day']>=p.split)]
        v['updates']=distinct(active)
        v['switches']=distinct(changed)
        v['bands']={name:partition(p,x,y,names==name) for name in BANDS}
        v['event_rows']=active.sum()
        v['match_u']=((x['q']>0)!=(b['U']['q']>0)).sum()
        assert sum(sum(m['n']) for m in v['bands'].values())==len(y)
        if k in 'ABC':
            left,right=arr[k]['net'],arr['T']['net']
            v['joint_loss']=sums(np.minimum((-left).clip(min=0),(-right).clip(min=0)),p.split)
            v['loss']=sums((-left).clip(min=0),p.split)
            v['joint_dates']=sums(np.minimum((-left.sum(1)).clip(min=0),(-right.sum(1)).clip(min=0)),p.split)
            v['active_both']=(arr[k]['active']&arr['T']['active']).sum()
            v['screen_ok']=p.screen_ok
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
                alternative=min(t['vs_V' if k=='C' else 'vs_U']['daily'])>0,
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')),
                term=k!='C' or min(t['vs_T']['term'])>0)


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)
