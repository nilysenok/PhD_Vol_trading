"""Isolated verified-document parsing, no source text crosses stdout."""
import json,sys,subprocess,re
from pathlib import Path
from operations import analyze,SafeStop
REPO=Path(__file__).resolve().parents[6];COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
def main():
 p=json.load(sys.stdin);path=p['path'];expected=p['expected_sha256']
 if not re.fullmatch(r'docs/plany/gibrid/kartochki/K[0-9][A-Za-z0-9_.-]*\.md',path) or '..' in path:raise SafeStop('path_scope')
 if not re.fullmatch('[0-9a-f]{64}',expected) or p['commit']!=COMMIT:raise SafeStop('version_scope')
 tree=subprocess.check_output(['git','ls-tree','-z',COMMIT,'--',path],cwd=REPO,stderr=subprocess.DEVNULL)
 try:meta,pp=tree.rstrip(b'\0').split(b'\t');mode,kind,oid=meta.split(b' ')
 except ValueError:raise SafeStop('tree_metadata') from None
 if mode not in (b'100644',b'100755') or kind!=b'blob' or pp!=path.encode():raise SafeStop('not_ordinary_file')
 raw=subprocess.check_output(['git','cat-file','blob',COMMIT+':'+path],cwd=REPO,stderr=subprocess.DEVNULL)
 calls,summary=analyze(raw,path,expected,p['lines'])
 print(json.dumps(dict(status='PASS',calls=calls,summary=summary),ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 try:main()
 except SafeStop as e:print(json.dumps(dict(status='STOP',kind=e.kind,line=e.line)));sys.exit(1)
 except Exception:print(json.dumps(dict(status='STOP',kind='technical_error',line=0)));sys.exit(1)
