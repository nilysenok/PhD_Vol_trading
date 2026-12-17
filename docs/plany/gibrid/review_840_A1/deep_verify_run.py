"""Root-authorized independent fixed deep840 audit; no fits/new candidates."""
import argparse
import json
from pathlib import Path
import numpy as np
from .deep_verify_gate import gate,digest,D,V,P,RECEIPT_SHA
from .deep_verify_losses import weights,contrast,close
from .deep_verify_science import source,components
from . import deep_verify_registry as registry


def metadata(actual,expected):
    if isinstance(expected,np.ndarray) and expected.ndim==0:
        metadata(actual,expected[()])
    elif isinstance(expected,np.ndarray):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):metadata(a,b)
    elif isinstance(expected,np.datetime64):assert actual==str(expected)
    elif isinstance(expected,(float,np.floating)) and not np.isfinite(expected):
        assert actual['type']=='NONFINITE_SOURCE_METADATA'
        assert actual['kind']==('NaN' if np.isnan(expected) else str(float(expected)))
    else:assert actual==expected


def load(key,process,head,native,exposure):
    paths=[D/'early_840_A1_inputs'/process['file'],D/'early_840_A1'/head['file'],D/'civil_provider_dev/data'/native['file']]
    for path,record in zip(paths,(process,head,native)):assert digest(path)==record['sha256']
    with np.load(paths[0],allow_pickle=False) as data:
        fields={'query_ready','query_x','query_mu','query_LJ','query_state','names','s','h','tag','block','cut','train_s','train_v','train_i'}
        fields|={k for k in data.files if k.startswith('process_')}
        q={k:data[k].copy() for k in fields}
    with np.load(paths[1],allow_pickle=False) as data:
        h={k:data[k].copy() for k in ('head_policy','forecasts','fit_take')}
        if str(h['head_policy'])=='FULL':h.update({k:data[k].copy() for k in ('S_private','S_shared','H_private','H_shared')})
    with np.load(paths[2],allow_pickle=False) as data:
        y,v=data['Y'].copy(),data['v'].copy()
        np.testing.assert_array_equal(data['s'],q['s']);np.testing.assert_array_equal(data['L_J'],q['query_LJ'])
        np.testing.assert_array_equal(data['names'],q['names']);assert int(data['h'])==int(q['h'])
    def rawsha(a):
        from hashlib import sha256
        return sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
    assert rawsha(y)==exposure['labels_sha256']
    for j,name in enumerate(('C840','H840','S840','K840')):assert rawsha(h['forecasts'][j])==exposure['forecasts_sha256'][name]
    assert rawsha(q['query_LJ'])==exposure['forecasts_sha256']['L_J']
    for path,record in zip(paths,(process,head,native)):assert digest(path)==record['sha256']
    return q,h,y,v


def run():
    receipt,heads,processes,natives,exposure=gate()
    events=registry.empty();transfers=[];concentrations=[];blocks=[]
    for key in sorted(heads):
        out=json.loads((P/(key+'.json')).read_text())
        q,h,y,v=load(key,processes[key],heads[key],natives[key],exposure[key])
        assert out['new_fits']==0 and out['source_model_admission'] is False
        ok,w=weights(y);ready=q['query_ready'];s=np.broadcast_to(q['s'][:,None],y.shape)
        assert (s[ok]<v[ok]).all();np.testing.assert_array_equal(out['ok'],ok)
        np.testing.assert_array_equal(out['ready'],ready);close(out['weights'],w)
        np.testing.assert_array_equal(out['origin'],s.astype(str));np.testing.assert_array_equal(out['target_date'],v.astype(str))
        assert out['context']['quality_labels_sha256']==exposure[key]['labels_sha256']
        assert out['context']['process_sha256']==processes[key]['sha256']
        assert out['context']['head_sha256']==heads[key]['sha256']
        assert out['context']['native_sha256']==natives[key]['sha256']
        for field in ('counts','active','ell','state_cold','filtered_counts','civil_counts','pair_D','pi',
                      'pair_i','pair_next_date','pair_e','pair_age','pair_en','pair_reward','pair_weight'):
            if 'process_'+field in q:metadata(out['source']['raw_process_'+field],q['process_'+field])
        assert (q['train_v'][:,2]<q['cut']).all()
        assert out['source']['native_teacher_rows']==len(q['train_s'])
        assert out['source']['native_fit_selected_rows']==len(h['fit_take'])
        np.testing.assert_array_equal(out['source']['native_teacher_counts'],np.bincount(q['train_i'],minlength=17))
        source(out,q);components(out,q,h);assert set(out['contrasts'])=={'SH','SK','CLJ'}
        events['h']=int(q['h'])
        for label,j,k in (('SH',2,1),('SK',2,3),('CLJ',0,None)):
            row=out['contrasts'][label];base=q['query_LJ'] if k is None else h['forecasts'][k]
            rho,b,linear,gain=contrast(row,y,h['forecasts'][j],base,ok,w,s.astype(str),v.astype(str))
            registry.collect(events,label,str(q['tag']),q['names'],s.astype(str),v.astype(str),ok,gain)
            registry.records(row,str(q['tag']),q['names'],s.astype(str),v.astype(str),ok,gain,int(q['h']))
            if str(h['head_policy'])=='FULL' and label!='CLJ':
                fields=('stationary','residual') if label=='SK' else ('private','common','gamma_C_change','gamma_H_change','gamma_S','cap_residual')
                c=out['components' if label=='SK' else 'refit_components'];total=np.zeros(int(ready.sum()))
                for field in fields:
                    expected=np.where(ok[ready],w[ready]*(rho[ready]-1)*np.asarray(c[field]),0.)
                    close(row['linear_component_gain'][field],expected);total+=expected
                close(total.sum(),linear.sum())
            for transfer in row['transfer_rows']:
                assert (transfer['branch'],transfer['block'],transfer['h'],transfer['contrast'])==(str(q['tag']),str(q['block']),int(q['h']),label)
            transfers.extend(row['transfer_rows']);concentrations.append(dict(key=key,contrast=label,groups=row['concentration']))
        blocks.append(dict(key=key,passed=True));print('PASS '+key,flush=True)
    summary=json.loads((P/'summary.json').read_text());count=registry.verify(summary,events,transfers,concentrations)
    for name,value in receipt['outputs_sha256'].items():assert digest(P/name)==value
    result=dict(passed=True,files=54,blocks=blocks,receipt_sha256=RECEIPT_SHA,all55_output_hashes_verified=True,
        independent_stationary_mixing_components=True,origin_target_profiles_scale=True,concentration=True,
        target_episode_records=count,no_cross_h_pooled_loss=True,contrasts=['SH','SK','CLJ'],
        new_model_fits=0,new_forecasts=0,additional_quality_candidates=0,raw_source_reads=0,final_reads=0,
        exact_released_DEV_Y_and_HEAD_read=True,source_model_admission=False,final_admission=False)
    path=V/'deep_actual_validation.json';raw=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if path.exists():assert path.read_text()==raw,'PRESERVE_PRIOR_VERDICT'
    else:path.write_text(raw)
    print('PASS54 fixed diagnostic audit',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--actual-root-authorized',action='store_true');args=parser.parse_args()
    if not args.actual_root_authorized:raise SystemExit('CLOSED: explicit root actual command required')
    run()
