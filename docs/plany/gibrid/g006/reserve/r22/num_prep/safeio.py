"""Own file and hash barriers, no path execution or external references."""
from pathlib import Path
import hashlib,json,os,stat

def canonical(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
def sha(data):return hashlib.sha256(data).hexdigest()
def read(path,root):
    p=Path(path);root=Path(root)
    assert p.is_relative_to(root)
    for part in [root]+list(reversed(list(p.parents)[:len(p.parts)-len(root.parts)]))+[p]:
        assert not part.is_symlink(),str(part)
    fd=os.open(p,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
    with os.fdopen(fd,'rb') as f:
        info=os.fstat(f.fileno());assert stat.S_ISREG(info.st_mode) and info.st_nlink==1
        return f.read()

def verify(path,digest,root):
    data=read(path,root);assert sha(data)==digest,str(path);return data

def hexsha(value):
    assert isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
    return value
