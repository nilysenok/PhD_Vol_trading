"""Recreate the exact 131 filenames alongside a restored 115 executable, without new trials."""
from pathlib import Path
import tempfile
import subprocess
import sys
import json
import hashlib
from unittest.mock import patch
import s3audit as audit

HERE = audit.HERE


def reconstruct(directory):
    source = HERE/'s3pairs131.py'
    raw = subprocess.check_output(['git','show','6c28c8ad3:./s3pairs.py'],cwd=HERE)
    original = subprocess.check_output(['git','show','2219905e4:./s3pairs.py'],cwd=HERE)
    assert source.read_bytes()==raw and (HERE/'s3pairs.py').read_bytes()==original
    evidence = json.loads((HERE/'log131.jsonl').read_text().splitlines()[0])
    assert evidence['files']['s3pairs.py']==hashlib.sha256(raw).hexdigest()
    root = Path(directory)/'series02'
    root.mkdir()
    for name in set(evidence['files'])|{'REPORT131.md','VERIFY131.md','log131.jsonl','out131.json'}:
        target = root/name
        if name=='s3pairs.py':
            target.write_bytes(raw)
        else:
            assert (HERE/name).is_file()
            target.symlink_to(HERE/name)
    return root


if __name__=='__main__':
    assert __debug__ and sys.argv[1:3]==['131','01']
    with tempfile.TemporaryDirectory(dir=audit.BASE,prefix='audit131-') as tmp:
        view = reconstruct(tmp)
        with patch.object(audit,'HERE',view):
            audit.main(131,'01')
