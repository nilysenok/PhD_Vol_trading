"""Independent bounded-CSV replay; explicit root flag; no project metric imports."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
VALUES=HERE/'h152_dev2018_values'
OUT=HERE/'h152_dev2018_descriptive'
BUDGET=HERE.parent/'research_strategy_20261217/dev_oracle_budget/summary.csv'
NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
INPUTS={
 VALUES/'IDENTITY.json':'a5ec35d74a9ed09eba603502a1a1a33c0439a89bd674f0ef73fa1876020c38e4',
 VALUES/'H152_full_2018_h1.csv':'28db008fe7b11a4c77d57e67c3a39effcbf78b5b8673f3ec70a8b3b03ea30966',
 VALUES/'H152_full_2018_h5.csv':'754fea66313164afb1de3b8b858adceac11395e4317df72b704f26ffe4eaf786',
 VALUES/'H152_full_2018_h22.csv':'1c40110456735aa4958fd8dccca0c5bc0926e7d4a9b531b3e3c6426e223d232f',
 BUDGET:'297eefc4e4d3f104083e08485f315d6fdb00a0e6b9dd900f960a5fd736d9d42c'}
OUTPUTS={'RUN_INTENT.json': '82141716e8653eed0cd59cd91d018815c8232ca067dffef22165b4489c1bab61', 'EXPOSURE.jsonl': '1025c20cd4ba69b217f35763b69d11acbab0b0ae320463394e5508a48bdcb25d', 'summary.csv': '2fbebadf6925734d6a38e0dbeaf495c5cb8d845c03fe1a6df6abf05c2ef27a8f', 'per51.csv': 'bf6e399a199924aece7b2420c3a4216b0f68c18b688a1a0f48f68f2553ee2a53', 'RECEIPT.json': 'dc931b2cf85e265061d7c3744dfa5e7a2918f9e956861e7e70adced819788d43'}  # Opaque pre-freeze hashes only.


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def equal(actual,expected):
    assert np.isfinite(float(actual)) and abs(float(actual)-float(expected))<=1e-11,(actual,expected)


def calculations(rows):
    names=np.array([r['ticker'] for r in rows])
    assert set(names)==set(NAMES)
    assert len({(r['ticker'],r['date']) for r in rows})==len(rows)
    assert all('2018-01-01'<=r['date'][:10]<r['tp'][:10]<'2019-01-01' for r in rows)
    f=np.array([float(r['H152_P22']) for r in rows]);y=np.array([float(r['rv']) for r in rows])
    assert np.isfinite(f).all() and np.isfinite(y).all() and (f>0).all() and (y>0).all()
    ratio=y/f;loss=ratio-np.log(ratio)-1
    weight=np.array([1/(17*np.count_nonzero(names==n)) for n in names])
    summary=dict(n=len(rows),m17_qlike=float(np.sum(weight*loss)),
        pooled_rmse=float(np.sqrt(np.mean((f-y)**2))),pooled_mae=float(np.mean(abs(f-y))))
    papers={}
    for name in NAMES:
        use=names==name;r=ratio[use];e=f[use]-y[use];average=float(np.mean(r))
        papers[name]=dict(n=int(use.sum()),qlike=float(np.mean(loss[use])),
            rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
            mean_ratio=average,constant_oracle_gain=average-1-np.log(average))
    for kind,labels in [('overall',np.array(['ALL']*len(rows))),('origin',np.array([r['date'] for r in rows])),('name',names)]:
        gain=0.
        for group in np.unique(labels):
            use=labels==group;mass=weight[use].sum();mean=np.sum(weight[use]*ratio[use])/mass
            gain+=mass*(mean-1-np.log(mean))
        summary[kind+'_oracle_gain']=float(gain)
    equal(np.mean([r['qlike'] for r in papers.values()]),summary['m17_qlike'])
    equal(np.mean([r['constant_oracle_gain'] for r in papers.values()]),summary['name_oracle_gain'])
    return summary,papers


def run():
    proof=HERE/'H152_DESCRIPTIVE_INDEPENDENT.json'
    assert not proof.exists()
    assert set(OUTPUTS)=={'RUN_INTENT.json','EXPOSURE.jsonl','summary.csv','per51.csv','RECEIPT.json'}
    for path,expected in INPUTS.items():
        assert digest(path)==expected
    for name,expected in OUTPUTS.items():
        assert digest(OUT/name)==expected
    identity=json.loads((VALUES/'IDENTITY.json').read_text())
    receipt=json.loads((OUT/'RECEIPT.json').read_text())
    assert identity['passed'] and not identity['metrics']
    assert receipt['passed'] and receipt['summary_rows']==3 and receipt['per_name_rows']==51
    assert receipt['counter_before']==228542 and receipt['counter_after']==228545
    assert receipt['diagnostic_baseline_evaluations']==3 and receipt['candidate_procedures']==0
    assert not receipt['formal_admission'] and not receipt['progress_to_goals']
    for name,expected in receipt['output_sha256'].items():
        assert digest(OUT/name)==expected
    exposure=[json.loads(line) for line in (OUT/'EXPOSURE.jsonl').read_text().splitlines()]
    assert [(r['h'],r['diagnostic_number']) for r in exposure]==[(1,228543),(5,228544),(22,228545)]
    assert all(r['candidate_procedures']==0 and r['diagnostic_evaluations']==1 for r in exposure)
    summary={int(r['h']):r for r in read_csv(OUT/'summary.csv')}
    papers={(int(r['h']),r['ticker']):r for r in read_csv(OUT/'per51.csv')}
    prior={int(r['h']):r for r in read_csv(BUDGET) if r['baseline']=='LJ' and r['branch']=='T2019' and r['year']=='2018'}
    assert len(summary)==3 and len(papers)==51 and set(prior)=={1,5,22}
    result=[]
    for h in (1,5,22):
        rows=read_csv(VALUES/f'H152_full_2018_h{h}.csv')
        assert list(rows[0])==['ticker','date','tp','H152_P22','rv']
        computed,personal=calculations(rows)
        assert len(rows)==identity['records'][str(h)]['rows']
        for field,value in computed.items():
            equal(summary[h][field],value)
        for name,fields in personal.items():
            for field,value in fields.items():
                equal(papers[h,name][field],value)
        equal(summary[h]['LJ_prior_m17'],prior[h]['baseline_loss'])
        equal(summary[h]['descriptive_H152_minus_LJ'],computed['m17_qlike']-float(prior[h]['baseline_loss']))
        for kind in ('overall','origin','name'):
            equal(summary[h]['LJ_prior_'+kind+'_oracle_gain'],prior[h][kind+'_oracle_gain'])
        result.append(dict(h=h,**computed))
    proof.write_text(json.dumps(dict(passed=True,summaries=3,per_name_rows=51,
        counter_increment_this_replay=0,candidate_procedures=0,source_archive_reads=0,
        result=result,input_sha256={str(k):v for k,v in INPUTS.items()},output_sha256=OUTPUTS,
        scope='DESCRIPTIVE_CURRENT_ARCHIVE_FULL2018_NOT_TVALIDATION_NOT09_NO_SELECTION'),indent=2)+'\n')
    print('PASS independent NumPy bounded3CSV/3summary/51names/oracles/receipt+counter; replay increment0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual-root-authorized',action='store_true',required=True)
    parser.parse_args();run()
