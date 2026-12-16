"""K835 support-only correction; immutable verified nuisance cache reuse."""
from hashlib import sha256
import subprocess
import sys
from .screen591 import ROOT

EXPECTED={'full':'7c1c8406092954acd5ce8344d26c1db85922eee763f805c21747956b9e214348',
          'T2019':'743abc5397d8634fb35e566cfd5c2c4c0fffece0acd7cc5efde22f2e1bf2ad9e'}


def main():
    repo=ROOT.parents[2]
    assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git','branch','--show-current'],cwd=repo).strip()==b'gl3-v-gibrid'
    card=ROOT/'kartochki/K835_krug832.md'
    assert subprocess.check_output(['git','show','HEAD:'+str(card.relative_to(repo))],cwd=repo).strip()==card.read_bytes().strip()
    for tag,digest in EXPECTED.items():
        path=ROOT/f'early_830/prefix_{tag}.npz'
        assert sha256(path.read_bytes()).hexdigest()==digest
    assert not list((ROOT/'early_832').glob('*'))
    subprocess.run([sys.executable,str(ROOT/'deep_832/support_gate.py')],check=True)


if __name__=='__main__':main()
