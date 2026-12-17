"""Temporary opaque same-QUALITY/deep54 guard cases, no numerical decoders."""
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
from . import architecture_deep_guard as own
from models_v2.gl3v.gibrid import options_quality_guard841 as primary,a1_input840 as base


def main():
    with TemporaryDirectory() as name:
        root=Path(name);here=root/'review_841';out=root/'deep_841/diagnostics';quality=root/'quality';doc=root/'prospective_841'
        for p in (here,out,quality,doc):p.mkdir(parents=True)
        def write(p,x):p.write_text(json.dumps(x))
        def opaque(p,data):p.write_bytes(data);return own.digest(p)
        plan=doc/'DEEP_PLAN.md';opaque(plan,b'FIXED_PLAN');auth=doc/'QUALITY_READ_AUTH.json'
        write(auth,dict(deep_allowed=True,deep_scope='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY',deep_plan_sha256=own.digest(plan)))
        permit={'fixture':'same completed purpose'}
        from models_v2.gl3v.gibrid.a1_native840 import expected_keys
        heads={key:{} for key in expected_keys()};exposure=quality/'EXPOSURE.jsonl';exposure.write_text('\n'.join(json.dumps(dict(key=k)) for k in sorted(heads)))
        outputs={p:opaque(quality/p,b'OPAQUE_SCORES') for p in ('ledger.csv','groups.csv','days.csv','decision.csv')}
        qr=quality/'QUALITY_RECEIPT.json';write(qr,dict(permit=permit,ledger_rows=1296,counter_after=228542,exposure_sha256=own.digest(exposure),outputs_sha256=outputs))
        lock=root/'deep_841/IO_CODE_LOCK.json';write(lock,dict(files={},quality_exposure_sha256=own.digest(exposure),same_quality_auth_sha256=own.digest(auth),quality_receipt_sha256=own.digest(qr)))
        evidence=dict(same_quality_permit=permit,same_quality_auth_sha256=own.digest(auth),quality_receipt_sha256=own.digest(qr))
        write(out/'RUN_INTENT.json',evidence)
        hashes={k+'.npz':opaque(out/(k+'.npz'),b'DEEP_OPAQUE') for k in sorted(heads)};hashes['summary.npz']=opaque(out/'summary.npz',b'SUMMARY_OPAQUE')
        dr=out/'DEEP_RECEIPT.json';write(dr,dict(scope='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY',files=54,keys=sorted(heads),extra_fits=0,new_forecasts=0,extra_quality_candidates=0,significance_computed=0,final_panels_read=0,admission_gate_changed=False,raw_H_moments_pooled=False,evidence=evidence,outputs_sha256=hashes))
        code=here/'code.py';h=opaque(code,b'CODE');write(here/'architecture_DEEP_PREPARATION.json',dict(source_sha256={'review_841/code.py':h}))
        args=SimpleNamespace(deep_root_authorized=True,quality_auth_sha256=own.digest(auth),quality_receipt_sha256=own.digest(qr),io_lock_sha256=own.digest(lock),receipt_sha256=own.digest(dr))
        with patch.object(own,'ROOT',root),patch.object(own,'OUT',out),patch.object(own,'HERE',here),patch.object(primary,'AUTH',auth),patch.object(primary,'OUT',quality),\
             patch.object(primary,'preflight',return_value=(permit,heads,{},{})),patch.object(base,'frozen'):
            assert len(own.authorize(args)[1])==54
            paths=[auth,qr,lock,code,exposure,out/(sorted(heads)[-1]+'.npz'),quality/'decision.csv',out/'RUN_INTENT.json']
            for path in paths:
                before=path.read_bytes();path.write_bytes(b'TAMPER')
                try:own.authorize(args)
                except (AssertionError,ValueError,json.JSONDecodeError):pass
                else:raise AssertionError('Changed purpose/bytes accepted')
                finally:path.write_bytes(before)
    print('PASS DEEP841 sameauthority/fourpins/whole54+summary+8tamper STOP; decoder0')


if __name__=='__main__':main()
