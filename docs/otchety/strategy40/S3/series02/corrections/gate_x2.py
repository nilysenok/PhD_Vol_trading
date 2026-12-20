"""Also pin the pre-code clarification that was published after the X1 package."""
from unittest.mock import patch
import subprocess
import sys
import s3remedy as s

base = s.freeze


def freeze(n):
    path = s.HERE/'CLOCK2.md'
    subprocess.run(['git','diff','--exit-code','HEAD','--',str(path)],check=True)
    subprocess.run(['git','ls-files','--error-unmatch','--',str(path)],check=True,stdout=subprocess.DEVNULL)
    return dict(base(n),**{path.name:s.digest(path)})


if __name__=='__main__':
    with patch.object(s,'freeze',freeze):
        s.s.main(int(sys.argv[1]),sys.argv[2],s.setup)
