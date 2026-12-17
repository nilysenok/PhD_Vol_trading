"""Fixed-cut STATE9 from raw dates<origin; no native-presence or target mask."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from ..parameters import decode,readonly
from ..adjoint_filter import forward
from ..filter import begin,receive,posterior
from .keys import day,NAMES
from .prefix import build
from .frame import SourceDomainError


@dataclass(frozen=True)
class CutModel:
    prefix: object
    parameters: tuple
    initial: tuple
    status: str


def bind(prefix,diagonal_theta=None,joint_theta=None,fit_passed=False):
    if prefix.status=='SOURCE_DOMAIN_FAILURE':raise SourceDomainError(prefix.records)
    if prefix.status=='COLD_NO_FIT':return CutModel(prefix,(),(),'COLD_NO_FIT')
    if not fit_passed:raise ValueError('842_SUCCESSFUL_FIT_REQUIRED')
    parameters=[];initial=[]
    for theta in (diagonal_theta,joint_theta):
        p=decode(theta,prefix.location);_,mean,P,_=forward(p,prefix.prepared)
        parameters.append(p);initial.append(begin(p,prefix.cut-1,mean,P))
    return CutModel(prefix,tuple(parameters),tuple(initial),'READY')


def issue(model,source,origins,block_end):
    raw=np.asarray(origins)
    if raw.ndim!=1 or raw.dtype.kind!='M' or np.isnat(raw).any():raise ValueError('842_ISSUE_AXIS')
    s=raw.astype('datetime64[D]');s.setflags(write=False);end=day(block_end)
    if not np.array_equal(s,raw) or (s[1:]<=s[:-1]).any() or (s.astype(int)<model.prefix.cut).any() or (s.astype(int)>end).any():
        raise ValueError('842_ISSUE_CLOCK')
    if len(s) and int(s[-1].astype(int))-1>source.endpoint:raise ValueError('842_UNKNOWN_PAST_COVERAGE')
    probe=build(source,np.datetime64(model.prefix.cut,'D'),model.prefix.config_digest,model.prefix.code_digest)
    if probe.cache_key!=model.prefix.cache_key:raise ValueError('842_CHANGED_FIT_PREFIX')
    if model.status=='COLD_NO_FIT':return dict(status='COLD_NO_FIT',s=s,names=NAMES,needs_cold_reference=True)
    states=list(model.initial);means=[];covariances=[];keys=[];digest=sha256(bytes.fromhex(model.prefix.past_digest))
    cursor=model.prefix.cut;seen=len(model.prefix.records)
    for origin in s.astype(int):
        while cursor<int(origin):
            marks=source.marks(cursor,strict=True);seen+=len(marks)
            digest.update(json.dumps([r.identity() for r in marks],separators=(',',':')).encode());digest.update(str(cursor).encode())
            states=[receive(p,state,cursor,[r.payload() for r in marks]) for p,state in zip(model.parameters,states)]
            cursor+=1
        current=[posterior(p,state) for p,state in zip(model.parameters,states)]
        means.append([x[0] for x in current]);covariances.append([x[1] for x in current])
        keys.append(dict(origin=str(np.datetime64(int(origin),'D')),last_processed=str(np.datetime64(int(origin)-1,'D')),
                         past_keys_seen=seen,past_digest=digest.hexdigest()))
    return dict(status='READY',s=s,names=NAMES,mean=readonly(np.asarray(means).reshape(-1,2,18)),covariance=readonly(np.asarray(covariances).reshape(-1,2,18,18)),
        pi=model.prefix.pi,prefix_key=model.prefix.cache_key,receipt_audit=tuple(keys),
        state_kind='STATE9_RAW_STRICTLY_BEFORE_ORIGIN',native_presence_filtered=False,source_model_admission=False)


def cold_reference(model,native,provider):
    if model.status!='COLD_NO_FIT':raise ValueError('842_COLD_REFERENCE_ONLY_COLD_ISSUE')
    if day(native.cut)!=model.prefix.cut:raise ValueError('842_COLD_REFERENCE_CUT')
    value=np.asarray(provider(native.key,fields=('L_J',)),float)
    if value.shape!=(len(native.s),17) or not np.isfinite(value).all() or (value<=0).any():raise ValueError('842_COLD_LJ_REFERENCE')
    return dict(status='COLD_NO_FIT',s=native.s,D=value.copy(),J=value.copy(),fitted=False)
