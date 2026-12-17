"""Independent coverage negativecase: UNKNOWN day must not become implicit closure."""
from datetime import date
from hashlib import sha256
import json
from ..civil_provider_production_runtime.clock import Barrier,Kind,Policy
from ..civil_provider_production_runtime.source import packet,Queue,Manifest
from ..civil_provider_production_runtime.provider import Provider
from ..civil_provider_production_runtime.sessions import Sessions
from ..civil_provider_production_runtime.engine import Stop
names=tuple('PURE_'+str(i) for i in range(17));snapshot='a'*64
universe=sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
prior=date(2014,12,31);row=packet(prior,names[0],1.,0.,'v1',snapshot)
manifest=Manifest(names,snapshot,Policy.DATED,{(prior,names[0]):row.receipt.body_sha256})
p=Provider('full',names,universe,manifest,date(2014,1,1));q=Queue([row]);s=Sessions(names,{n:(prior,) if n==names[0] else () for n in names},date(2014,1,1),prior,snapshot)
fit=Barrier(Kind.FIT00,date(2015,1,1));p.advance(fit,q);s.verify_prefix(p,fit)
# Jan1 issue needs only known past throughDec31, not knowledge of a Jan1 session.
issue=Barrier(Kind.ISSUE09,date(2015,1,1));requests=p.advance(issue,q);s.verify_prefix(p,issue)
for r in requests:p.engine.seal(r,2.,dict(feature='1'*64,state='2'*64,source='3'*64,parameter='4'*64),False)
# Jan2 requires proof about Jan1, outside declared calendar coverage.
issue=Barrier(Kind.ISSUE09,date(2015,1,2));p.advance(issue,q)
try:s.verify_prefix(p,issue)
except Stop:print('PASS independent datedprefix completeness bound; currentday still exogenous')
else:raise AssertionError('UNKNOWN Jan1 outside coverage silently accepted as absent')
