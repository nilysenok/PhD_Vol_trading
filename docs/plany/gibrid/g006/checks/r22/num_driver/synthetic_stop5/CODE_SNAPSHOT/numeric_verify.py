"""Verify own gated-driver NUM outputs and every direct numerical obligation."""
from pathlib import Path
from fractions import Fraction as F
import gzip
import hashlib
import json
from mpmath import iv
from portable import digest,unpack,bounds,read_frac,verify_round,verify_overlap,I,normalized,Stop
import proof_codec
import rank
import signals
from fixture import NAMES


def rotation(raw,effective,policy):
    if effective!=(raw[-1:]+raw[:-1] if policy in ['DC','UC'] else raw):
        raise Stop('rotation differs')


def check(path):
    path=Path(path).resolve()
    here=Path(__file__).resolve().parent
    if here not in path.parents:
        raise Stop('only own synthetic output')
    manifest=json.loads((path/'manifest.json').read_text())
    if manifest['stage']!='NUM_S' or manifest['E_openings']!=0:
        raise Stop('not an artificial NUM archive')
    all_rows={}
    for name,value in manifest['files'].items():
        if name not in {k+'.jsonl.gz' for k in ['models','training','daily','certificates','geometry','provenance']}:
            raise Stop('unexpected stream path')
        stream_path=path/name
        if hashlib.sha256(stream_path.read_bytes()).hexdigest()!=value:
            raise Stop('stream SHA differs')
        with gzip.open(stream_path,'rt') as stream:
            all_rows[name[:-9]]=[json.loads(line) for line in stream]
        if name=='geometry.jsonl.gz':
            from transport import restore_geometry
            all_rows[name[:-9]]=[restore_geometry(path,manifest,r) for r in all_rows[name[:-9]]]
        if len(all_rows[name[:-9]])!=manifest['counts'][name[:-9]]:
            raise Stop('stream count differs')
    key=lambda r:tuple(r[k] for k in ['branch','block','s'])
    daily={key(r):r for r in all_rows['daily']}
    geo={key(r):r for r in all_rows['geometry']}
    if set(daily)!=set(geo):
        raise Stop('geometry day keys differ')
    expected={(k,p) for k,r in daily.items() for p in signals.POLICIES if r['policy_status'][p]['status']=='ready'}
    observed=set()
    proof_cache={}
    for k,g in geo.items():
        if not g['ready']:
            for name in ['norm_D_squared','norm_U_squared','dot','cosine','zero_D','zero_U','unresolved_signs']:
                if g[name] is not None:
                    raise Stop('cold numeric geometry not null')
            if g['day_proof'] is None:
                continue
        day=daily[k];p=g['day_proof']
        if digest(p)!=g['proof_sha256']:
            raise Stop('day proof SHA differs')
        b,x,mu=[[float.fromhex(v) for v in day[name]] for name in ['B','X','mu_saved']]
        full=proof_codec.decode(p['rank_proof'],b,x,mu)
        if p['inputs']!=[[n,bv,xv,mv] for n,bv,xv,mv in zip(NAMES,day['B'],day['X'],day['mu_saved'])]:
            raise Stop('rank proof RN64 inputs differ')
        if digest([p['inputs'][i] for i in full['active_indices']])!=p['portable_A_sha256']:
            raise Stop('portable A SHA differs')
        q,a,rebuilt=rank.build(b,x,mu)
        proof_cache[k]=(full,a)
    comparisons=0
    for row in all_rows['certificates']:
        k=key(row);pk=(k,row['policy'])
        if pk in observed:
            raise Stop('duplicate certificate key')
        observed.add(pk)
        g=geo[k];day=daily[k]
        if row['proof_ref']['sha256']!=g['proof_sha256'] or row['proof_ref']['key']!=g['day_proof']['key']:
            raise Stop('certificate proof link differs')
        full,a=proof_cache[k];iv.dps=row['precision']
        if row['rank']!=full['rank'] or row['active_indices']!=full['active_indices']:
            raise Stop('certificate rank differs')
        raw,effective=row['z_raw'],row['z_effective']
        rotation(raw,effective,row['policy'])
        for field in [raw,effective]:
            if any(not F(0)<=read_frac(v['lo'])<=read_frac(v['hi'])<=F(1) for v in field):
                raise Stop('signal range differs')
        for cert,pi in zip(row['rounding_proofs'],row['pi_ideal']):
            verify_round(cert)
            if cert['proof']['interval']!=pi:
                raise Stop('rounding proof does not bind pi')
        for cert in row['complement_rounding_proofs']:
            verify_round(cert)
        if row['pi_saved']!=day['pi_saved'][row['policy']]:
            raise Stop('saved certificate/daily differ')
        for label,vector in [('ideal',[unpack(v) for v in row['delta_ideal']]),
                ('saved',[I(F.from_float(float.fromhex(v))-F(1,2)) for v in row['pi_saved']]),
                ('complement',[I(F.from_float(float.fromhex(v))-F(1,2)) for v in row['complement_saved']])]:
            for j in range(5):
                direct=normalized([ar[j]*vector[i] for ar,i in zip(a,full['active_indices'])])
                for field in ['balance','ratio']:
                    verify_overlap(direct[field],row['guarantees'][label][j][field])
                if read_frac(row['guarantees'][label][j]['ratio']['hi'])>F(1,10**12):
                    raise Stop('published guarantee above tolerance')
                comparisons+=1
    if expected!=observed:
        raise Stop('certificate composition differs')
    for row in all_rows['models']:
        coarse=row['coarse']
        if coarse['cold']:
            if any(coarse[k] is not None for k in ['M','rhs','center','beta','qbar','residual','precision']):
                raise Stop('cold coarse parameters not null')
            continue
        iv.dps=coarse['precision']
        beta=[unpack(v) for v in coarse['beta']]
        for matrix,rhs,cert in zip(coarse['M'],coarse['rhs'],coarse['residual']):
            direct=normalized([unpack(a)*b for a,b in zip(matrix,beta)],unpack(rhs))['ratio']
            verify_overlap(direct,cert)
            if read_frac(cert['hi'])>F(1,10**12):
                raise Stop('coarse equation above tolerance')
            comparisons+=1
        for channel in ['S','M','F']:
            model=row['loadings'][channel]
            direct=normalized([unpack(model['denominator'])*unpack(model['beta'])],unpack(model['numerator']))['ratio']
            verify_overlap(direct,model['residual']);comparisons+=1
    return dict(status='PASS_DRIVER_DIRECT_READER',counts=manifest['counts'],
                direct_balance_checks=comparisons,artificial_only=manifest['artificial_only'],E_openings=0)



