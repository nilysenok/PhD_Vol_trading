"""Pure observer binding to own old S structure; no history execution."""
from datetime import date,timedelta
import hashlib
import json
from adapter import Stop

NAMES=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']


def legacy_certificate_sha(obj):
    # Original independent history_streams.canonical: deliberately NO trailing LF.
    if not isinstance(obj,dict):
        raise Stop('old certificate must be an object')
    data=json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def observation(old_rows,new_daily,cut,stop):
    if len(old_rows)!=17 or [r['ticker'] for r in old_rows]!=NAMES:
        raise Stop('old issuance names/order/key count differs')
    previous=(date.fromisoformat(new_daily['s'])-timedelta(days=1)).isoformat()
    if new_daily['source_cut']!=previous or new_daily['fit_cut']!=cut:
        raise Stop('NUM time boundary differs')
    for i,old in enumerate(old_rows):
        if old['source_cut']!=cut or not cut<=old['s']<stop:
            raise Stop('old independent boundary differs')
        if any(old[k]!=new_daily[k] for k in ['branch','block','s','ready_D','ready_U','ready_S']):
            raise Stop('old/new observation key/readiness differs')
        for field,target in [('B','B'),('X','X'),('mu_old','mu_saved')]:
            if old[field]!=new_daily[target][i]:
                raise Stop('old/new RN64 input differs')
        if set(old['pi'])!=set(new_daily['pi_saved']):
            raise Stop('old/new policy set differs')
        for policy,value in old['pi'].items():
            if value!=new_daily['pi_saved'][policy][i]:
                raise Stop('old/new saved probability differs')
    return dict(status='PASS_OBSERVER_STRUCTURE',source_cut=previous,fit_cut=cut)


def certificate(context,old_geometry,obj,registry):
    key=tuple(context[k] for k in ['branch','block','s','policy'])
    if key not in registry:
        raise Stop('old certificate key not in fixed registry')
    if old_geometry['s']!=context['s'] or old_geometry['policy']!=context['policy']:
        raise Stop('old geometry key differs')
    if old_geometry['sha256']!=registry[key] or legacy_certificate_sha(obj)!=registry[key]:
        raise Stop('old internal certificate SHA not reproduced')
    return dict(key=list(key),original_sha256=registry[key],status='OLD_CERTIFICATE_REPRODUCED')
