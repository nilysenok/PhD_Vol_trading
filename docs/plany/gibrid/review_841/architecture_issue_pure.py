"""841 inactive/common/activeunknown/samefitK/cap fixtures, no real values."""
import numpy as np
from .architecture_issue import issue


def main():
    active=np.arange(9);p=27;z=np.ones((3,17,3));z[:,9:]=np.nan
    C=np.ones((3,4));level=np.ones((3,3));u=np.array([.3,-.4,.01])
    common=np.ones((3,17),bool);common[1,2]=False
    legacy=np.ones((3,17),bool);legacy[:,9:]=False;legacy[0,0]=False
    z[2,1]=np.nan;anchor=np.linspace(.5,2.,51).reshape(3,17)
    beta=np.zeros(p+21);beta[:3]=[.5,.5,.5];beta[p]=.4;beta[-1]=.8
    S,bS,ready=issue(beta,active,z,C,level,u,common,legacy,anchor,'S')
    K,bK,readyK=issue(beta,active,z,C,level,u,common,legacy,anchor,'S',True)
    np.testing.assert_array_equal(ready,readyK)
    assert not ready[0,0] and not ready[2,1] and not ready[1,2] and ready[:,9:].all()
    np.testing.assert_array_equal(S[~ready],anchor[~ready]);np.testing.assert_array_equal(K[~ready],anchor[~ready])
    np.testing.assert_allclose((bS-bK)[ready],np.broadcast_to(beta[-1]*u[:,None],anchor.shape)[ready],atol=1e-15,rtol=0)
    np.testing.assert_allclose(np.log(S/K),np.clip(bS,-.5,.5)-np.clip(bK,-.5,.5),atol=1e-15,rtol=0)
    # The private cap can suppress the common source contrast at one name.
    assert abs(np.log(S[1,0]/K[1,0]))<abs(np.log(S[1,9]/K[1,9]))
    print('PASS841 originalprivate/common issue, unknownfallback, samefitK exactclip, no0NaN; actual0')


if __name__=='__main__':main()
