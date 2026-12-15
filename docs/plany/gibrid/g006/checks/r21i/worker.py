"""Isolated source-text boundary: only structural JSON crosses stdout."""
import subprocess,sys,json,re
from pathlib import Path
from structure import index,IndexErrorSafe
COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
REPO=Path(__file__).resolve().parents[6]
def main():
 path,expected=sys.argv[1:]
 if not re.fullmatch(r'docs/plany/gibrid/kartochki/K[0-9][A-Za-z0-9_.-]*\.md',path) or '..' in path:raise IndexErrorSafe('path_scope')
 if not re.fullmatch('[0-9a-f]{64}',expected):raise IndexErrorSafe('expected_sha')
 tree=subprocess.check_output(['git','ls-tree','-z',COMMIT,'--',path],cwd=REPO,stderr=subprocess.DEVNULL)
 try:meta,p=tree.rstrip(b'\0').split(b'\t');mode,kind,oid=meta.split(b' ')
 except ValueError:raise IndexErrorSafe('tree_metadata') from None
 if mode not in (b'100644',b'100755') or kind!=b'blob' or p!=path.encode():raise IndexErrorSafe('not_ordinary_file')
 raw=subprocess.check_output(['git','cat-file','blob',COMMIT+':'+path],cwd=REPO,stderr=subprocess.DEVNULL)
 result=index(raw,path,expected)
 print(json.dumps(dict(status='PASS_STRUCTURAL_INDEX',rows=result),ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 try:main()
 except IndexErrorSafe as e:print(json.dumps({'status':'STOP','kind':e.kind}));sys.exit(1)
 except Exception:print(json.dumps({'status':'STOP','kind':'technical_error'}));sys.exit(1)
