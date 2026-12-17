"""Independent artificial M17, reference breadth, and release-gate checks."""
from pathlib import Path
import sys, hashlib, json, ast
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import evaluate839 as m
tree=ast.parse(Path(__file__).with_name('quality.py').read_text())
constants={node.targets[0].id:ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('FINAL','REFS')}
assert constants['FINAL']==m.RULES and constants['REFS']==m.REFS
rng=np.random.default_rng(839)
s=np.arange('2016-01-04','2016-01-13',dtype='datetime64[D]')
y=np.exp(rng.normal(size=(len(s),17))); y[0,:8]=np.nan; y[1,:4]=0
labels=('B',)+m.REFS+('S',)
assert len(labels)==16 and len(set(labels))==16 and not any(k.endswith('V') for k in labels)
f={k:np.exp(rng.normal(scale=.3,size=y.shape)) for k in labels}
h={k:hashlib.sha256(v.astype('<f8').tobytes()).hexdigest() for k,v in f.items()}
out={'ledger':[],'groups':[]}; m.quality_adapter(np.arange(17),s,True,y,f,np.zeros(y.shape,int),h,out)
loss={}
for row in out['ledger']:
    k=row['rule']; q=[]; rm=[]; ma=[]
    for i in range(17):
        keep=y[:,i]>0; r=y[keep,i]/f[k][keep,i]; e=y[keep,i]-f[k][keep,i]
        q.append(np.mean(r-np.log(r)-1)); rm.append(np.sqrt(np.mean(e*e))); ma.append(np.mean(abs(e)))
    loss[k]=np.mean(q)
    np.testing.assert_allclose([row['loss'],row['rmse'],row['mae']],[np.mean(q),np.mean(rm),np.mean(ma)],atol=1e-14,rtol=0)
    assert row['sha256']==h[k]
    for axis in ('ticker','month','t'):
        np.testing.assert_allclose(sum(r['dq'] for r in out['groups'] if r['rule']==k and r['axis']==axis),loss[k]-loss['B'],atol=1e-14,rtol=0)
# Artificial full annual decision: strict all14 references, 9 personal wins and 3/4 quarters.
rows=[]; groups=[]; support=[]
for block in ['2015Q1','2015Q2','2015Q3','2015Q4','2016']:
    support.append(dict(branch='full',h=1,block=block,active=1))
    for k in labels:
        rows.append(dict(branch='full',h=1,block=block,rule=k,loss=0 if k=='S' else 1,rmse=1,mae=1))
for i in range(17):
    for k in labels: groups.append(dict(branch='full',h=1,axis='ticker',key=str(i),rule=k,dq=0 if k=='S' and i<9 else 1))
ledger=pd.DataFrame(rows); group=pd.DataFrame(groups); sup=pd.DataFrame(support)
assert m.decisions(ledger,group,sup).passed.item()==1
bad=ledger.copy(); bad.loc[(bad.rule=='K')&(bad.block=='2016'),'loss']=0
assert m.decisions(bad,group,sup).passed.item()==0
sup.loc[sup.block=='2016','active']=0
assert m.decisions(ledger,group,sup).passed.item()==0
result={'passed':True,'historical_values_read':False,'rules':16,'references':14,'unequal_valid_counts':True,'decisions_breadth_and_strictness':True,'scorer_sha256':hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()}
Path(__file__).with_name('scorer_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS independent artificial M17/group/SHA/all14-reference/actual-support decision checks')
