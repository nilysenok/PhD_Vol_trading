"""Document metadata only. Resolver interface never exposes blob contents."""
import re
COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
PREFIX='docs/plany/gibrid/kartochki/'

def valid_path(value):
    if not value.startswith(PREFIX):return False
    name=value[len(PREFIX):]
    return bool(re.fullmatch(r'K[0-9][A-Za-z0-9_.-]*\.md',name)) and '..' not in name

def presence(entry,path):
    if not entry:return 'absent_in_pinned_commit'
    try:
        left,right=entry.rstrip(b'\0').split(b'\t');mode,kind,oid=left.split(b' ')
    except ValueError:return 'invalid_git_metadata'
    if right!=path.encode():return 'invalid_git_metadata'
    if mode not in (b'100644',b'100755') or kind!=b'blob':return 'not_ordinary_file'
    return 'ordinary_file'

def build(rows,resolver):
    refs=[];ids=[];seen={};versions={}
    for ordinal,row in enumerate(rows):
        item={'ordinal':ordinal,'n':row[0],'pravilo':row[1]}
        for kind,p,s in (('card',row[2],row[3]),('amendment',row[4],row[5])):
            if kind=='amendment' and p==s=='':
                item[kind+'_reference_id']=None;item[kind+'_status']='no_recorded_amendment';continue
            key=COMMIT,p,s
            if key not in seen:
                rid=len(refs);seen[key]=rid
                status='confirmed_metadata'
                if not p or not s:status='incomplete_amendment_reference' if kind=='amendment' else 'missing_card_reference'
                elif not valid_path(p):status='unknown_reference_format'
                elif not re.fullmatch('[0-9a-f]{64}',s):status='unknown_expected_sha'
                allowed=valid_path(p)
                git=presence(resolver(COMMIT,p),p) if allowed else 'not_checked'
                if status=='confirmed_metadata' and git!='ordinary_file':status='unknown_git_presence'
                refs.append(dict(reference_id=rid,commit=COMMIT,path=p if allowed else None,
                    expected_sha256=s,reference_status=status,git_presence=git,
                    actual_sha256_status='not_read',section_whitelist=[],section_status='not_authorized',
                    conflicting_declared_version=False))
                if allowed:versions.setdefault((COMMIT,p),set()).add(s)
            item[kind+'_reference_id']=seen[key]
        ids.append(item)
    for ref in refs:
        if ref['path'] is not None and len(versions[(COMMIT,ref['path'])])>1:
            ref['conflicting_declared_version']=True;ref['reference_status']='conflicting_declared_version'
    return ids,refs
