"""Past-only private kernels, cluster influence and data-dependent peer shrink."""
import math
import numpy as np


def stats(rows,context,policy,origin):
    selected=[];ix=list(policy.features);now=np.asarray(context)[ix]
    if not np.isfinite(now).all():return None
    for task,target,ratio,old in rows:
        age=origin-target
        if age<=0:raise ValueError('NONMATURE_RISK_ROW')
        if policy.window_days is not None and age>policy.window_days:continue
        old=np.asarray(old)[ix]
        if not np.isfinite(old).all():continue
        delta=(old-now)/np.asarray(policy.scales)
        distance=.5*float(delta@delta) if policy.kernel=='GAUSSIAN' else float(abs(delta).sum())
        weight=math.exp(-policy.memory_rate*age-distance)
        if weight:selected.append((target//policy.block_days,weight,ratio))
    W=math.fsum(w for _,w,_ in selected)
    if not W:return None
    mean=math.fsum(w*r for _,w,r in selected)/W;influence={};block_weight={}
    for block,w,r in selected:
        influence[block]=influence.get(block,0.)+w*(r-mean)/W
        block_weight[block]=max(block_weight.get(block,0.),w)
    peak=max(block_weight.values());scaled=[w/peak for w in block_weight.values()]
    effective=math.fsum(scaled)**2/math.fsum(w*w for w in scaled)
    prior=policy.prior_variance/(policy.prior_mass+effective)
    variance=math.fsum(x*x for x in influence.values())+prior
    return dict(mean=mean,influence=influence,variance=variance,mass=W,effective_clusters=effective,clusters=len(influence))


def estimate(rows,current,policy):
    local=stats([r for r in rows if r[0]==current.task],current.context,policy,current.origin)
    if local is None or local['clusters']<policy.min_clusters:return dict(status='COLD_RISK')
    peers=[]
    if policy.peers!='NONE':
        tasks=sorted({r[0] for r in rows if r[0]!=current.task and (policy.peers=='ALL' or r[0][1]==current.task[1])})
        for task in tasks:
            value=stats([r for r in rows if r[0]==task],current.context,policy,current.origin)
            if value is not None:peers.append(value)
    peer_influence={};peer_blocks=set()
    if peers:
        center=math.fsum(p['mean'] for p in peers)/len(peers)
        between=math.fsum((p['mean']-center)**2 for p in peers)/len(peers)
        for peer in peers:
            for block,value in peer['influence'].items():peer_influence[block]=peer_influence.get(block,0.)+value/len(peers)
            peer_blocks.update(peer['influence'])
        peer_prior=policy.prior_variance/(policy.prior_mass+len(peer_blocks))
        peer_variance=math.fsum(v*v for v in peer_influence.values())+peer_prior
        pooling=local['variance']/(local['variance']+peer_variance+between)
    else:
        center=1.;between=0.;peer_prior=policy.prior_variance
        pooling=policy.prior_mass/(policy.prior_mass+local['effective_clusters'])
    mean=(1-pooling)*local['mean']+pooling*center
    blocks=set(local['influence'])|set(peer_influence)
    joint={b:(1-pooling)*local['influence'].get(b,0.)+pooling*peer_influence.get(b,0.) for b in blocks}
    variance=math.fsum(v*v for v in joint.values())+(1-pooling)**2*policy.prior_variance/(policy.prior_mass+local['effective_clusters'])+pooling**2*(peer_prior+between)
    width=policy.uncertainty*math.sqrt(variance)/mean
    try:low,high=mean*math.exp(-width),mean*math.exp(width)
    except OverflowError:return dict(status='UNREPRESENTABLE_UNCERTAINTY')
    if not all(math.isfinite(v) and v>0 for v in (mean,low,high)):return dict(status='UNREPRESENTABLE_UNCERTAINTY')
    return dict(status='READY',mean=mean,lower=low,upper=high,pooling=pooling,variance=variance,
        clusters=local['clusters'],effective_clusters=local['effective_clusters'],peer_tasks=len(peers),market_blocks=len(blocks),
        barrier=policy.barrier*(1+math.sqrt(variance)),uncertainty='CLUSTER_PROXY_NOT_CI')
