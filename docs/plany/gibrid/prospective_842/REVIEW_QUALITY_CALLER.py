"""Independent fake54/prefix13 guard check; no actual packet/source/proof reads."""
import copy,json,tempfile
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_evaluate as r
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import schedule


def check():
    with patch.object(r,'CONFIG',Path('/does/not/exist')):
        for mode in ('support','quality'):
            try:r.preflight(mode)
            except PermissionError:pass
            else:raise AssertionError('ROOT_DENY_BEFORE_IO')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'forecasts/native').mkdir(parents=True);(root/'fits').mkdir()
        defs=schedule();scopes={};files={}
        for key,d in defs.items():
            prefix=sha256(str(d['cut']).encode()).hexdigest()
            scopes[d['tag'],d['block']]=dict(tag=d['tag'],block=d['block'],prefix_key=prefix)
            path=root/'forecasts/native'/(key+'.npz');path.write_bytes(('INVENTED '+key).encode())
            files[key]=dict(file='native/'+key+'.npz',sha256=r.digest(path),fit_prefix_key=prefix)
        fit=dict(completed=True,scopes=list(scopes.values()),delivery_keys=54)
        fp=root/'fits/FIT_RECEIPT.json';fp.write_text(json.dumps(fit))
        forecasts=dict(completed=True,files=files,fit_receipt_sha256=r.digest(fp))
        qp=root/'forecasts/FORECAST_RECEIPT.json';qp.write_text(json.dumps(forecasts))
        proof=dict(passed=True,fit_receipt_sha256=r.digest(fp),forecast_receipt_sha256=r.digest(qp),prefix_keys=sorted({x['prefix_key'] for x in scopes.values()}),delivery_keys=sorted(defs),independent_training_performed=True)
        assert len(proof['prefix_keys'])==13
        tp=root/'TRAIN.json';ip=root/'ISSUE.json';ap=root/'COUNTER.json';ap.write_text(json.dumps(dict(counter_after=228545)))
        tp.write_text(json.dumps(proof));ip.write_text(json.dumps(proof))
        c=dict(source_endpoints=dict(full='2016-12-31',T2019='2018-12-31'),support_read_allowed=True,quality_read_allowed=True,current_Y_allowed=True,runtime_sha256={},forecast_root='forecasts',fit_root='fits',counter_before=228545,counter_after=229949,independent_train=dict(path='TRAIN.json',sha256=r.digest(tp)),independent_forecast=dict(path='ISSUE.json',sha256=r.digest(ip)),metadata=dict(counter_anchor=dict(path='COUNTER.json',sha256=r.digest(ap))))
        cp=root/'CONFIG.json';cp.write_text(json.dumps(c))
        with patch.object(r,'REPO',root),patch.object(r,'CONFIG',cp),patch.object(r,'frozen',lambda path:None):
            r.preflight('quality',True)
            # Support must not read TRAIN proofs/counter nor open any NPZ payload.
            with patch.object(r,'proof',side_effect=AssertionError('SUPPORT_PROOF_READ')),patch.object(r,'metadata',side_effect=AssertionError('SUPPORT_COUNTER_READ')):
                r.preflight('support',True)
            negatives=0
            for mutate in (lambda d:d.update(independent_train=None),lambda d:d.update(independent_forecast=None),lambda d:d.update(current_Y_allowed=False),lambda d:d.update(counter_before=228542,counter_after=229946),lambda d:d.update(counter_after=229950)):
                bad=copy.deepcopy(c);mutate(bad);cp.write_text(json.dumps(bad))
                try:r.preflight('quality',True)
                except (ValueError,PermissionError):negatives+=1
                else:raise AssertionError('BAD_QUALITY_CONFIG')
            cp.write_text(json.dumps(c))
            for field,value in [('independent_training_performed',False),('prefix_keys',proof['prefix_keys'][:-1]),('delivery_keys',proof['delivery_keys'][:-1]),('fit_receipt_sha256','bad')]:
                bad=copy.deepcopy(proof);bad[field]=value;tp.write_text(json.dumps(bad))
                changed=copy.deepcopy(c);changed['independent_train']['sha256']=r.digest(tp);cp.write_text(json.dumps(changed))
                try:r.preflight('quality',True)
                except ValueError:negatives+=1
                else:raise AssertionError('BAD_TRAIN_PROOF')
            tp.write_text(json.dumps(proof));cp.write_text(json.dumps(c))
            print('PASS independent fake54/18/13 quality guards; root-deny; support no proof/counter reads;',negatives,'quality negatives; actual payloads0')
    return dict(passed=True,synthetic_only=True,actual_source_reads=0,actual_forecast_reads=0,actual_Y_reads=0,counter_mutations=0)


def bank_check():
    from models_v2.gl3v.gibrid import screen591,options_quality_io841
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'support').mkdir();(root/'forecasts').mkdir()
        receipt=root/'forecasts/FORECAST_RECEIPT.json';receipt.write_text('FAKE RECEIPT')
        support=root/'support/SUPPORT.json';support.write_text(json.dumps(dict(passed=False,forecast_receipt_sha256=r.digest(receipt))))
        bank=root/'BANK.md';bank.write_text('FAKE PREREGISTERED BANK')
        c=dict(quality_output='quality',support_output='support',forecast_root='forecasts',counter_before=228545,
            support_sha256=r.digest(support),metadata=dict(bank_design=dict(path='BANK.md',sha256=r.digest(bank))))
        with patch.object(r,'REPO',root),patch.object(r,'preflight',return_value=(c,{},{},{'fake_proofs':'PASS'})),patch.object(r,'frozen',lambda p:None),patch.object(r,'metadata',return_value={}),patch.object(screen591,'source',side_effect=AssertionError('FORBIDDEN_SOURCE_BEFORE_SUPPORT')),patch.object(options_quality_io841,'load',side_effect=AssertionError('FORBIDDEN_Y')):
            try:r.run_quality(True)
            except ValueError as e:assert str(e)=='842_STANDALONE_CONTRAST_SUPPORT_FAILED_NO_QUALITY'
            else:raise AssertionError('FAILED_SUPPORT_ACCEPTED')
        assert (root/'quality/BANK_ENTRY_PREQUALITY.json').exists()
        assert not (root/'quality/EXPOSURE.jsonl').exists()
    print('PASS fake independent technical bank entry survives standalone-support failure; source/Y/exposure0')


if __name__=='__main__':
    print(check());bank_check()
