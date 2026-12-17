"""Root-scoped STOP operand audit: one HEAD/quote, no labels or loss reader."""
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parents[4]
D=R/'docs/plany/gibrid'
V=D/'review_840_A1'
KEY='T2019_2015Q2_1'


def run():
    paths=[D/'early_840_A1_inputs'/(KEY+'.npz'),D/'early_840_A1'/(KEY+'.npz')]
    manifests=[D/'early_840_A1_inputs/manifest.json',D/'early_840_A1/manifest.json']
    shas=[]
    for path,manifest in zip(paths,manifests):
        expected=json.loads(manifest.read_text())['arrays'][KEY]['sha256']
        value=sha256(path.read_bytes()).hexdigest();assert value==expected;shas.append(value)
    with np.load(paths[0],allow_pickle=False) as data:
        ready=data['query_ready'].copy();x=data['query_x'][ready].copy()
    with np.load(paths[1],allow_pickle=False) as data:
        assert str(data['head_policy'])=='FULL'
        sp,ss,hp,hs=[data[k].copy() for k in ('S_private','S_shared','H_private','H_shared')]
        eta=data['eta'][:,ready].copy()
    assert np.isfinite(x).all() and all(np.isfinite(a).all() for a in (sp,ss,hp,hs))
    index=np.broadcast_to(np.arange(17),ready.shape)[ready]
    def scalar(matrix,vector):
        return np.array([math.fsum(float(a)*float(b) for a,b in zip(row,vector)) for row in matrix])
    alternatives=[]
    for matrix,vector in ((x[:,:2],ss[1:3]),(x[:,:2],hs[1:]),(x,ss[1:])):
        got=scalar(matrix,vector)
        stable=np.einsum('ij,j->i',matrix,vector,optimize=False)
        np.testing.assert_allclose(got,stable,atol=1e-14,rtol=0)
        warning=None
        try:
            old=matrix@vector
            np.testing.assert_allclose(got,old,atol=1e-14,rtol=0)
        except RuntimeWarning as exc: warning=str(exc)
        alternatives.append(dict(shape=list(matrix.shape),finite=True,
            scalar_einsum_maxabs=float(abs(got-stable).max(initial=0)),old_matmul_warning=warning))
    s=sp[index]+ss[0]+scalar(x,ss[1:])
    h=hp[index]+hs[0]+scalar(x[:,:2],hs[1:])
    k=sp[index]+ss[0]+scalar(x[:,:2],ss[1:3])
    for reconstructed,actual in ((s,eta[2]),(h,eta[1]),(k,eta[3])):
        np.testing.assert_allclose(reconstructed,actual,atol=1e-14,rtol=0)
    result=dict(passed=True,scope='ONE_FAILING_HEAD_OPERAND_ENGINEERING_AUDIT',key=KEY,
        source_files_sha256=shas,selected_rows=len(x),matrix_products=alternatives,
        issued_raw_S_H_K_identity=True,source_raw_RV_reads=0,target_Y_reads=0,loss_reads=0,
        new_model_fits=0,new_forecasts=0,threshold_or_mask_changes=False,
        recovery='NEW_VERSION_AND_OUTPUT_ONLY; preserve original frozen pure/IO and STOP/partial outputs')
    target=V/'deep_operand_validation.json';target.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':run()
