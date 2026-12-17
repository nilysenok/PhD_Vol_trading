"""Independent fake-git authorization tests on real S11 guard; no HTTP."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import copy,json
from docs.plany.gibrid.source_s11_initial_plan import guard as G
MANDATORY=('PLAN.md','CONTRACT.md','UNIVERSE.json','.gitignore','guard.py','collector.py','transport.py','parser.py','text.py','toy.py')
def encoded(v):return (json.dumps(v,sort_keys=True)+'\n').encode()
def sha(v):return sha256(v).hexdigest()
def check():
    universe=G.universe();seen=set()
    auth=dict(scope=G.SCOPE,read_allowed=True,network_allowed=True,max_GET=6,max_body_bytes=1000000,max_total_bytes=6000000,root_grant_path='ROOT_SOURCE_GRANT.json')
    flags=('redirects_allowed','retries_allowed','source_admission','model_features_allowed','price_RV_Y_allowed');auth.update({k:False for k in flags})
    def scenario(kind=None,field=None,value=None,omit=None,bad_git=None,branch='gl3-v-gibrid',caller=None):
        u=copy.deepcopy(universe);a=copy.deepcopy(auth);r=dict(scope=G.SCOPE,code_review_passed=True)
        if kind=='auth':a[field]=value
        if kind=='universe':u[field]=value
        bodies={G.HERE/name:('locked:'+name).encode() for name in MANDATORY};bodies[G.HERE/'UNIVERSE.json']=encoded(u)
        lock=dict(scope=G.SCOPE,files={str(p.relative_to(G.REPO)):sha(v) for p,v in bodies.items() if p.name!=omit})
        if kind=='lock':lock[field]=value
        bodies[G.HERE/'SOURCE_CODE_LOCK.json']=encoded(lock);a['code_lock_sha256']=sha(encoded(lock));bodies[G.HERE/'AUTH.json']=encoded(a)
        r['source_code_lock_sha256']=a['code_lock_sha256']
        if kind=='review':r[field]=value
        review_path=G.REPO/'fake_S11_review.json';bodies[review_path]=encoded(r)
        grant=dict(scope=G.SCOPE,root_approved=True,source_collection_allowed=True,auth_sha256=sha(encoded(a)),code_lock_sha256=a['code_lock_sha256'],universe_sha256=sha(encoded(u)),independent_code_review=str(review_path.relative_to(G.REPO)),independent_code_review_sha256=sha(encoded(r)))
        if kind=='grant':grant[field]=value
        bodies[G.HERE/'ROOT_SOURCE_GRANT.json']=encoded(grant)
        def read(p,*args,**kwargs):
            if p not in bodies:raise AssertionError('unexpected body/source read:'+str(p))
            return bodies[p]
        def git(command,**kwargs):
            if command[1]=='rev-parse':return str(G.REPO)+'\n'
            if command[1]=='branch':return branch+'\n'
            assert command[1]=='show';p=G.REPO/command[2].split(':',1)[1];seen.add(p);return b'changed' if p==bad_git else read(p)
        with patch.object(Path,'read_bytes',read),patch.object(Path,'read_text',lambda p,*a,**k:read(p).decode()),patch.object(G.subprocess,'check_output',git):return G.authorize(caller)
    permit=scenario(caller=G.HERE/'collector.py');assert len(permit['documents'])==6;count=0
    cases=[('auth','scope','OTHER'),('auth','read_allowed',False),('auth','network_allowed',False),('auth','max_GET',7),('auth','max_body_bytes',1000001),('auth','max_total_bytes',6000001),('lock','scope','OTHER'),('grant','root_approved',False),('grant','auth_sha256','wrong'),('grant','universe_sha256','wrong'),('review','code_review_passed',False),('review','scope','OTHER'),('universe','host','unrequested.invalid'),('universe','documents',universe['documents'][:-1])]+[('auth',k,True) for k in flags]
    for kind,field,value in cases:
        try:scenario(kind,field,value)
        except ValueError:count+=1
        else:raise AssertionError('unsafe scope accepted:'+kind+':'+field)
    for name in MANDATORY:
        try:scenario(omit=name)
        except ValueError:count+=1
        else:raise AssertionError('unlocked helper allowed:'+name)
    for p in list(seen):
        try:scenario(bad_git=p)
        except ValueError:count+=1
        else:raise AssertionError('uncommitted input allowed:'+str(p))
    for kwargs in [dict(branch='main'),dict(caller=G.REPO/'unknown.py')]:
        try:scenario(**kwargs)
        except ValueError:count+=1
        else:raise AssertionError('unqualified caller accepted')
    return dict(passed=True,fake_git_negative_cases=count,closure_paths=10,exact_documents=6,actual_HTTP=0)
if __name__=='__main__':print(check())
