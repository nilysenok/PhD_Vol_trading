"""Deterministic synthetic-only archive and content-addressed daily proofs."""
from pathlib import Path
import gzip,hashlib,json
from numeric import canonical,digest,validate_dates,enclosure,rn_proof,real,certified_enclosures
from certificates import export,geometry,POLICIES
from s_digest import certificate as legacy_digest
MENU=('B','X','Q0','D','C','DC','DN','U','UP','UV','UC','UN','S','SM','SF','SG','SN')
FILES=('models','training','daily','certificates','geometry','provenance')
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')

def day(branch,block,cut,s,B,X,mu,scores,raw_cut,ready,mu_ideal=None,proof_registry=None):
    assert branch=='SYNTHETIC', 'Historical export is not authorized'
    assert len(B)==len(X)==len(mu)==17
    key=[branch,block,s];timing=validate_dates(s,cut,raw_cut,'author')
    daily=dict(branch=branch,block=block,s=s,cut=cut,**timing)
    daily.update(B=[x.hex() for x in B],X=[x.hex() for x in X],mu_saved=[x.hex() for x in mu],
                 ready_D=ready['D'],ready_U=ready['U'],ready_S=ready['S'])
    ideals=[real(x) for x in mu] if mu_ideal is None else mu_ideal
    enc,rn_proofs,precision=certified_enclosures(ideals,mu)
    daily.update(mu_ideal=enc,mu_RN64_proofs=rn_proofs,mu_precision=precision)
    values={k:[(.0 if k=='B' else 1. if k=='X' else .5).hex()]*17 for k in MENU}
    status={k:dict(status='deterministic' if k in ('B','X','Q0') else 'cold') for k in MENU}
    certs=[];proofs={};deltas={};provenance=[]
    proof_registry={} if proof_registry is None else proof_registry
    links={}
    for policy in POLICIES:
        group='S' if policy in ('S','SM','SF','SG') else 'U' if policy in ('U','UP','UV','UC') else 'D'
        if not ready[group]:continue
        assert policy in scores
        cert,proof,delta,legacy=export(B,X,mu,scores[policy],policy,list(NAMES),key)
        cert.update(branch=branch,block=block,s=s,cut=cut)
        proof_sha=digest(proof)
        if proof_sha not in proof_registry:
            proof_registry[proof_sha]=key
            proofs[proof_sha]=proof
        cert['proof_ref']['day_key']=proof_registry[proof_sha]
        links[proof_sha]=proof_registry[proof_sha]
        certs.append(cert);deltas[policy]=delta
        values[policy]=cert['pi_saved'];status[policy]={'status':'ready'}
        if policy in ('D','U','S'):
            complement={'D':'DN','U':'UN','S':'SN'}[policy]
            values[complement]=cert['complement_saved']
            status[complement]={'status':'ready','source_policy':policy,'operation':'ideal_complement'}
        provenance.append({'key':[branch,block,s,policy,'certificate'],
                           'old_sha256':legacy_digest(legacy),'purpose':'certificate',
                           'status':'REPRODUCED_SYNTHETIC','serialization':'own s_digest.certificate'})
    daily.update(pi_saved=values,policy_status=status,proofs=proofs,proof_links=links)
    geo=geometry(deltas.get('D'),deltas.get('U'),ready['D'] and ready['U'])
    geo.update(branch=branch,block=block,s=s,cut=cut)
    return daily,certs,geo,provenance

def verify_reference(daily,cert,days=None):
    ref=cert['proof_ref']
    query_daily=daily
    own_key=[daily['branch'],daily['block'],daily['s']]
    if ref['day_key']!=own_key:
        assert days is not None, 'external proof requires frozen day whitelist'
        daily=days[tuple(ref['day_key'])]
    proof=daily['proofs'][ref['sha256']]
    assert digest(proof)==ref['sha256']
    assert proof['rank']==cert['rank'] and proof['active_indices']==cert['active_indices']
    identity=[[NAMES[i],query_daily['B'][i],query_daily['X'][i],query_daily['mu_saved'][i]] for i in cert['active_indices']]
    assert proof['portable_A_sha']==digest(identity),'referenced proof belongs to another A'
    return proof

class Archive:
    def __init__(self,path,expected_keys):
        self.path=Path(path)
        assert self.path.name.startswith('SYNTHETIC_'), 'Synthetic-only guard'
        self.path.mkdir(exist_ok=False)
        self.expected={k:set(map(tuple,v)) for k,v in expected_keys.items()}
        self.seen={k:set() for k in FILES};self.rows={k:0 for k in FILES}
        self.streams={};self.raw={}
        for k in FILES:
            self.raw[k]=(self.path/(k+'.jsonl.gz')).open('wb')
            self.streams[k]=gzip.GzipFile(filename='',fileobj=self.raw[k],mode='wb',mtime=0)
    def write(self,kind,key,row):
        assert kind in FILES and tuple(key) in self.expected[kind]
        assert tuple(key) not in self.seen[kind]
        self.streams[kind].write(canonical(row))
        self.seen[kind].add(tuple(key));self.rows[kind]+=1
    def seal(self):
        for k in FILES:
            self.streams[k].close();self.raw[k].close()
        assert self.seen==self.expected,'composition mismatch; never truncate'
        manifest={k:{'sha256':hashlib.sha256((self.path/(k+'.jsonl.gz')).read_bytes()).hexdigest(),
                      'rows':self.rows[k],'bytes':(self.path/(k+'.jsonl.gz')).stat().st_size} for k in FILES}
        (self.path/'manifest.json').write_bytes(canonical(manifest))
        freeze={'status':'SYNTHETIC_ONLY','E_opened':0,'history_opened':0,
                'manifest_sha256':digest(manifest),'expected_keys_sha256':digest({k:sorted(v) for k,v in self.expected.items()})}
        (self.path/'FREEZE.json').write_bytes(canonical(freeze))
        return manifest

def verify_archive(path):
    path=Path(path);freeze=json.loads((path/'FREEZE.json').read_text())
    manifest=json.loads((path/'manifest.json').read_text())
    assert digest(manifest)==freeze['manifest_sha256']
    assert set(manifest)==set(FILES)
    for k,item in manifest.items():
        p=path/(k+'.jsonl.gz');assert not p.is_symlink()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
    return manifest
