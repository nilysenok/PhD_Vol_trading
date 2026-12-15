"""Synthetic-only portable NUM assembly. No historical adapter exists here."""
from fractions import Fraction as F
from datetime import date,timedelta
from mpmath import iv
from portable import I,frac,pack,digest,round_certificate,Stop,PRECISIONS
import models
import training
import rank
import signals
from certificates import project,geometry,cold_geometry


def calculate(day,precision):
    if day.get('artificial') is not True:
        raise Stop('historical inputs not authorized')
    iv.dps=precision
    branch,block,cut,s=[day[k] for k in ['branch','block','cut','s']]
    previous=(date.fromisoformat(s)-timedelta(days=1)).isoformat()
    if day['raw_source_cut']!=cut or day['source_cut']!=previous or not cut<=s:
        raise Stop('wrong independent clock boundary')
    names=day['names'];b=day['B'];x=day['X']
    fitted=[];loadings={c:[] for c in ['S','M','F']};mr=[];tr=[];mu=[];mu_cert=[]
    for ticker,query in zip(names,day['queries']):
        records=day['records'][ticker]
        coarse,parameters=models.coarse(records)
        loads={}
        for channel in ['S','M','F']:
            loads[channel],internal=models.loading(records,channel)
            loadings[channel].append(internal)
        fitted.append(coarse)
        value=models.predict(parameters,query)
        rounded=round_certificate(value)
        mu.append(float.fromhex(rounded['saved']));mu_cert.append(rounded)
        mr.append(dict(branch=branch,block=block,cut=cut,ticker=ticker,
                       coarse=coarse,loadings=loads))
        for channel in ['coarse','S','M','F']:
            tr.append(training.export(records,branch,block,cut,ticker,channel,
                                      {'2015Q1':('2015-01-01','2015-04-01')}))
    beta_g=sum((v[1] for v in loadings['S']),I(0))/17
    for row in mr:
        row['beta_G']=pack(beta_g)
    ready=all(not v['cold'] for v in fitted)
    if ready and not all(row['loadings'][c]['ready'] for row in mr for c in ['S','M','F']):
        raise Stop('fixture has incomplete public support')
    pi={p:[(.5).hex()]*17 for p in signals.MENU}
    pi['B']=[(0.).hex()]*17;pi['X']=[(1.).hex()]*17
    common=dict(branch=branch,block=block,s=s,cut=cut)
    certs=[]
    if ready:
        q,a,proof=rank.build(b,x,mu)
        input_A=[[name,bv.hex(),xv.hex(),mv.hex()] for name,bv,xv,mv in zip(names,b,x,mu)]
        day_proof=dict(key=common,portable_A_sha256=digest([input_A[i] for i in proof['active_indices']]),
                       inputs=input_A,rank_proof=proof)
        proof_sha=digest(day_proof)
        z=signals.builders(b,x,mu,day['errors'],day['market'],loadings)
        deltas={};zeros={}
        for policy in signals.POLICIES:
            raw,effective,exact=z[policy]
            payload,delta=project(q,a,proof,raw,effective,exact)
            payload.update(common,policy=policy,proof_ref=dict(key=common,sha256=proof_sha),
                           rotation=1 if policy in ['DC','UC'] else 0)
            certs.append(payload);pi[policy]=payload['pi_saved']
            deltas[policy]=delta;zeros[policy]=payload['zero_witness']
        for complement,source in signals.COMPLEMENT.items():
            pi[complement]=next(r for r in certs if r['policy']==source)['complement_saved']
        zero_d=[dict(kind='outside_active',index=i) if i not in proof['active_indices'] else zeros['D'] for i in range(17)]
        zero_u=[dict(kind='outside_active',index=i) if i not in proof['active_indices'] else zeros['U'] for i in range(17)]
        geo=geometry(deltas['D'],deltas['U'],zero_d,zero_u)
        geo.update(common,day_proof=day_proof,proof_sha256=proof_sha)
    else:
        geo=dict(cold_geometry(),**common,day_proof=None,proof_sha256=None)
    statuses={p:dict(status='deterministic' if p in ['B','X','Q0'] else 'ready' if ready else 'cold',
                    complement_source=signals.COMPLEMENT.get(p)) for p in signals.MENU}
    daily=dict(common,B=[v.hex() for v in b],X=[v.hex() for v in x],
        mu_saved=[v.hex() for v in mu],mu_ideal=[r['proof']['interval'] for r in mu_cert],
        mu_rounding_proofs=mu_cert,ready_D=ready,ready_U=ready,ready_S=ready,
        policy_status=statuses,pi_saved=pi,raw_source_cut=day['raw_source_cut'],
        source_cut=previous,fit_cut=cut)
    return dict(models=mr,training=tr,daily=[daily],certificates=certs,geometry=[geo])


def refine(day):
    failures=[]
    for precision in PRECISIONS:
        try:
            return calculate(day,precision),failures
        except Stop as error:
            failures.append(dict(precision=precision,reason=str(error)))
    raise Stop(str(failures))
