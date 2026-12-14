"""Independent training-only directions for K351–353; no evaluation files."""
from pathlib import Path
import importlib.util
import hashlib
import json
import subprocess
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked345early',Path(__file__).with_name('krugi345_347_early.py'))
early=importlib.util.module_from_spec(s);s.loader.exec_module(early)
DOC=early.ROOT;REPO=DOC.parents[2]
BETA=DOC/'early_348/BETA.json';CHOICE=DOC/'early_345/CHOICE.json';CARD=DOC/'kartochki/K351_353_krugi348_350.md'


def gradient(frame,model,beta):
    x,_,_=early.robust.design(frame,model['columns'],np.asarray(model['mean']),np.asarray(model['scale']))
    ratio=early.robust.bounded_targets(frame)/frame.B.to_numpy()
    assert np.isfinite(x).all() and np.isfinite(ratio).all() and np.isfinite(beta).all()
    linear=np.einsum('ij,j->i',x,beta);weight=ratio*np.exp(-linear)
    assert np.isfinite(linear).all() and np.isfinite(weight).all()
    out=np.einsum('ij,i->j',x,1-weight)/len(x)+np.r_[0.,.02*np.asarray(beta)[1:]]
    assert np.isfinite(out).all()
    return out


def check_frozen():
    raw=BETA.read_bytes();stored=json.loads(raw);choice=json.loads(CHOICE.read_text())
    assert stored['card']==hashlib.sha256(CARD.read_bytes()).hexdigest()
    assert stored['choice']==hashlib.sha256(CHOICE.read_bytes()).hexdigest()
    committed=subprocess.check_output(['git','show','0a0b9f0db:docs/plany/gibrid/early_348/BETA.json'],cwd=REPO)
    assert committed==raw
    check=json.loads((DOC/'proverka/EARLY_345_347_CHECK.json').read_text())
    assert check['status']=='PASS' and check['choice_sha256']==stored['choice']
    return stored,choice


def audit():
    stored,choice=check_frozen();previous=json.loads((Path(__file__).with_name('CHOICE_345_INDEPENDENT.json')).read_text())
    independent={(r['period'],r['h'],r['round']):r for r in previous};rows=[];models=[]
    for period,year in [('full',2016),('T2019',2018)]:
        for h in (1,5,22):
            for n in (348,349,350):
                p=early.panel(f'{year}-12-31',h,n-3);train,valid=early.split(p,year)
                assert train.date.min().year==2014 and train.date.max().year==year-1
                assert train.tp.max()<pd.Timestamp(f'{year}-01-01') and train.date.max()<pd.Timestamp(f'{year}-01-01')
                assert train.tp.max()<valid.date.min()
                own=early.robust.fit(train,early.EXTRA);beta=np.asarray(own['beta']);frozen=np.asarray(stored[period][str(h)][str(n)])
                np.testing.assert_allclose(beta[-3:],frozen,rtol=2e-6,atol=2e-7)
                mixed=beta.copy();mixed[-3:]=frozen;g=float(abs(gradient(train,own,mixed)).max());assert g<2e-9,g
                item=choice[period][str(h)][str(n-3)];old=independent[period,h,n-3]
                assert item['active']==old['enabled'] and item['active']==(old['extra_m17']<old['base_m17'])
                assert len(train)==item['ntrain'] and len(valid)==item['nval']
                assert str(train.tp.max().date())==item['last_train'] and str(valid.date.min().date())==item['first_val']
                mean=train[early.EXTRA].to_numpy().mean(axis=0);scale=train[early.EXTRA].to_numpy().std(axis=0);scale[scale<1e-10]=1.
                np.testing.assert_allclose(mean,item['mean'],rtol=2e-12,atol=2e-13);np.testing.assert_allclose(scale,item['scale'],rtol=2e-12,atol=2e-13)
                score=early.m17(valid,early.prediction(valid,own));np.testing.assert_allclose(score,item['augmented'],rtol=2e-6,atol=2e-7)
                delta=float(abs(beta[-3:]-frozen).max())
                row=dict(period=period,h=h,round=n,active=item['active'],train_n=len(train),val_n=len(valid),first_train=str(train.date.min().date()),last_train_date=str(train.date.max().date()),last_train_tp=str(train.tp.max().date()),first_val=str(valid.date.min().date()),beta_delta=delta,mixed_gradient=g,validation_score=score)
                rows.append(row)
                models.append(dict(**row,columns=own['columns'],mean=own['mean'].tolist(),scale=own['scale'].tolist(),beta=beta.tolist(),stored_last3=frozen.tolist()))
                print('EARLY348',row,flush=True)
    out=DOC/'proverka';pd.DataFrame(rows).to_csv(out/'BETA_348_INDEPENDENT.csv',index=False)
    (out/'BETA_348_INDEPENDENT.json').write_text(json.dumps(models,ensure_ascii=False,indent=2)+'\n')
    report=dict(status='PASS',fits=18,beta_sha256=hashlib.sha256(BETA.read_bytes()).hexdigest(),choice_sha256=hashlib.sha256(CHOICE.read_bytes()).hexdigest(),card_sha256=hashlib.sha256(CARD.read_bytes()).hexdigest(),git_ref='0a0b9f0db',max_beta_delta=max(r['beta_delta'] for r in rows),max_mixed_gradient=max(r['mixed_gradient'] for r in rows),training_checker_uses_only_early_rows=True,
        chronology_note='Before this early audit, reviewer accidentally viewed initial CHANNELS348 lines for semantics; no forecast/QLIKE/DEEP rows read, no choices or coefficients changed. CHANNELS definitions subsequently fixed by owner:mean|x| and mean|x*a*beta| before clip(u).')
    (out/'EARLY_348_CHECK.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':audit()
