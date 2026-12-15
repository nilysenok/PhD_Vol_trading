"""Six-field metadata only; lookup can return Git metadata, never document bytes."""
import csv,io,re
from collections import Counter,defaultdict
from projector import FIELDS,Stop,line

COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
P_SHA='3b3c79e8725cc5d755aa3e378917217aa6c78c07cc5c47d6d8a648bd4b73d3a7'
PATH=re.compile(r'docs/plany/gibrid/kartochki/K[0-9][A-Za-z0-9_.-]*\.md\Z')
SHA=re.compile(r'[0-9a-f]{64}\Z')


def parse_projection(data,expected_roster,expected_duplicates=0,strict=True):
    reader=csv.reader(io.StringIO(data.decode('utf-8'),newline=''),strict=True)
    if next(reader,None)!=list(FIELDS):raise Stop('ProjectionSchema')
    rows=[];seen={};duplicates=0
    for record,values in enumerate(reader,1):
        if len(values)!=6:raise Stop('ProjectionColumnCount',record)
        raw,name=values[:2]
        if not raw or any(c not in '0123456789' for c in raw):raise Stop('IdentifierType',record)
        n=int(raw)
        if not 150<=n<=500:raise Stop('IdentifierRange',record)
        if not name:raise Stop('EmptyRule',record)
        pair=(n,name);refs=tuple(values[2:])
        if pair in seen:
            duplicates+=1
            if seen[pair]!=refs:raise Stop('InconsistentDuplicateReference',record)
            continue
        seen[pair]=refs
        rows.append(dict(ordinal=len(rows),n=n,pravilo=name,**dict(zip(FIELDS[2:],refs))))
    canonical=b'ordinal,n,pravilo\n'+b''.join(line((r['ordinal'],r['n'],r['pravilo'])) for r in rows)
    if canonical!=expected_roster:raise Stop('RosterMismatch')
    if duplicates!=expected_duplicates:raise Stop('DuplicateCountMismatch')
    if strict:
        counts=Counter(r['n'] for r in rows)
        if len(rows)!=1053 or set(counts)!=set(range(150,501)) or any(v!=3 for v in counts.values()):
            raise Stop('RosterCoverage')
    return rows,duplicates


def valid_path(path):return PATH.fullmatch(path) is not None and '..' not in path


def make_lock(rows,lookup):
    references=[];cache={};identifiers=[];unknown=[]
    def reference(path,expected,role):
        key=(COMMIT,path,expected)
        if key in cache:return cache[key]
        refid='d'+str(len(references)+1).zfill(4)
        r=dict(reference_id=refid,commit=COMMIT,path=path,expected_sha256=expected,
               actual_sha256='',actual_sha256_status='not_read',git_presence='not_checked',
               git_mode='',section_whitelist='[]',section_status='not_authorized',
               conflict_status='none')
        if not path or not expected:r['reference_status']='unknown_missing_reference_field'
        elif not valid_path(path):r['reference_status']='unknown_reference_format'
        elif SHA.fullmatch(expected) is None:r['reference_status']='unknown_expected_sha'
        else:
            meta=lookup(path)
            r.update(git_presence=meta['presence'],git_mode=meta.get('mode',''))
            r['reference_status']='metadata_only' if meta['presence']=='ordinary_file' else 'unknown_'+meta['presence']
        cache[key]=refid;references.append(r)
        return refid
    for row in rows:
        card=reference(row['card'],row['card_sha256'],'card')
        amendment='none'
        if row['amendment'] or row['amendment_sha256']:
            amendment=reference(row['amendment'],row['amendment_sha256'],'amendment')
        identifiers.append(dict(ordinal=row['ordinal'],n=row['n'],pravilo=row['pravilo'],
                                card_reference_id=card,amendment_reference_id=amendment,
                                amendment_status=('no_recorded_amendment' if amendment=='none' else
                                                  'incomplete_amendment_reference' if
                                                  bool(row['amendment'])!=bool(row['amendment_sha256'])
                                                  else 'recorded_reference')))
    versions=defaultdict(set)
    for r in references:
        if valid_path(r['path']):versions[r['path']].add(r['expected_sha256'])
    for r in references:
        if valid_path(r['path']) and len(versions[r['path']])>1:
            r['conflict_status']='conflicting_declared_version'
        if r['reference_status']!='metadata_only' or r['conflict_status']!='none':
            unknown.append(dict(reference_id=r['reference_id'],reason=r['reference_status'],
                                conflict_status=r['conflict_status']))
    by_id={r['reference_id']:r for r in references}
    for r in identifiers:
        relevant=[by_id[r['card_reference_id']]]
        if r['amendment_reference_id']!='none':relevant.append(by_id[r['amendment_reference_id']])
        r['provenance_status']='metadata_only' if all(x['reference_status']=='metadata_only' and
                                                    x['conflict_status']=='none' for x in relevant) else 'unknown_document_reference'
    return identifiers,references,unknown
