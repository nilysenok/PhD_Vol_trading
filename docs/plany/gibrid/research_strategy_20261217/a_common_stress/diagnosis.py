"""Read the ONE fake endpoint, no optimization or changed numerical settings."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .exercise import fixture
from models_v2.gl3v.gibrid.dynamic_joint_a.gradient_data import prepare
from models_v2.gl3v.gibrid.dynamic_joint_a.parameters import decode
from models_v2.gl3v.gibrid.dynamic_joint_a.gradient import evaluate as original
from models_v2.gl3v.gibrid.dynamic_joint_a.rts_gradient import evaluate as fast
from models_v2.gl3v.gibrid.dynamic_joint_a.rts_filter import forward
from models_v2.gl3v.gibrid.dynamic_joint_a.maths import multiply


def run():
    root=Path(__file__).parent;plan=json.loads((root/'PLAN.json').read_text())
    path=root/'output/RESULT.json';result=json.loads(path.read_text())['result']
    values=fixture(plan);m=plan['names'];theta=np.array(result['diagonal']['theta']);c=result['location']
    data=prepare([(t,[(i,'POSITIVE',float(v)) for i,v in enumerate(row)]) for t,row in enumerate(values)],m)
    par=decode(theta,c);a=original(theta,c,data,plan['tau_test_only']);b=fast(theta,c,data,plan['tau_test_only'])
    _,predicted,_,_=forward(par,data);minimum=[];condition=[]
    for _,P in predicted:
        S=multiply(multiply(par.loading,P),par.loading.T)+par.measurement
        eigen=np.linalg.eigvalsh(S);minimum.append(float(eigen[0]));condition.append(float(eigen[-1]/eigen[0]))
    R=np.linalg.eigvalsh(par.measurement);gap=abs(a['gradient']-b['gradient'])
    report=dict(result_sha256=sha256(path.read_bytes()).hexdigest(),R_min_eigenvalue=float(R[0]),
        R_max_eigenvalue=float(R[-1]),R_condition_number=float(R[-1]/R[0]),
        innovation_min_eigenvalue=min(minimum),innovation_max_condition_number=max(condition),
        J_difference=float(b['J']-a['J']),original_gradient_inf=float(abs(a['gradient']).max()),
        fisher_gradient_inf=float(abs(b['gradient']).max()),gradient_gap_inf=float(gap.max()),
        largest_gaps=[dict(coordinate=int(i),original=float(a['gradient'][i]),fisher=float(b['gradient'][i]),gap=float(gap[i]))
                      for i in np.argsort(gap)[-5:][::-1]],
        solver_rerun=False,threshold_changed=False,frozen_code_changed=False,
        cause_hypothesis='FISHER_R_INVERSE_CANCELLATION; independent verification pending',
        earlier_ad_hoc_diagnostic_matmul_warnings=True,
        current_diagnostic_uses_stable_einsum_and_Werror=True,source_reads=0)
    with (root/'output/DIAGNOSIS.json').open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(report)


if __name__=='__main__':run()
