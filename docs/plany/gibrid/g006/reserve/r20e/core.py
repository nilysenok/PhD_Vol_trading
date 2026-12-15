"""E metadata validation, complete-read checks and reference-to-ID propagation."""
import re

COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
PATH=re.compile(r'docs/plany/gibrid/kartochki/K[0-9][A-Za-z0-9_.-]*\.md\Z')
SHA=re.compile(r'[0-9a-f]{64}\Z')


class Stop(Exception):pass


def scope(refs,ids):
    if len(refs)!=122 or len(ids)!=1053:raise Stop('FrozenCoverage')
    keys=set();paths=set()
    for r in refs:
        if r['reference_id'] in keys or r['path'] in paths:raise Stop('DuplicateReference')
        keys.add(r['reference_id']);paths.add(r['path'])
        if r['commit']!=COMMIT or PATH.fullmatch(r['path']) is None or '..' in r['path']:raise Stop('ScopeViolation')
        if SHA.fullmatch(r['expected_sha256']) is None:raise Stop('ExpectedSHA')
        if r['reference_status']!='metadata_only' or r['git_presence']!='ordinary_file':raise Stop('UnconfirmedReference')
        if r['conflict_status']!='none' or r['actual_sha256_status']!='not_read':raise Stop('FrozenStatus')
    pairs=set()
    for ordinal,r in enumerate(ids):
        if int(r['ordinal'])!=ordinal or (r['n'],r['pravilo']) in pairs:raise Stop('FrozenIdentifiers')
        pairs.add((r['n'],r['pravilo']))
        if r['card_reference_id'] not in keys:raise Stop('OutsideD')
        if r['amendment_reference_id']!='none' and r['amendment_reference_id'] not in keys:raise Stop('OutsideD')


def tree(data,path):
    if not data:return None
    split=data.split(b'\0')
    if len(split)!=2 or split[1]:raise Stop('TreeMultiplicity')
    parts=split[0].split(b'\t')
    if len(parts)!=2 or parts[1]!=path.encode():raise Stop('TreeSubstitution')
    fields=parts[0].split(b' ')
    if len(fields)!=3 or fields[0] not in (b'100644',b'100755') or fields[1]!=b'blob':raise Stop('NonregularObject')
    if re.fullmatch(b'[0-9a-f]{40}',fields[2]) is None:raise Stop('TreeObject')
    return fields[2].decode('ascii')


def verdict(expected,result,size,producer_code=0,hasher_code=0):
    if producer_code or hasher_code or result is None:return 'unknown_stream_failure'
    if result.get('bytes_read')!=size:return 'unknown_incomplete_stream'
    actual=result.get('sha256','')
    if not isinstance(actual,str) or SHA.fullmatch(actual) is None:return 'unknown_hasher_output'
    return 'verified_sha256' if actual==expected else 'unknown_sha256_mismatch'


def identifier_results(ids,results):
    output=[]
    for r in ids:
        card=results[r['card_reference_id']]['status'];amend=r['amendment_reference_id']
        amendment='no_recorded_amendment' if amend=='none' else results[amend]['status']
        status='document_versions_verified' if card=='verified_sha256' and amendment in (
            'no_recorded_amendment','verified_sha256') else 'unknown_document_version'
        output.append(dict(ordinal=r['ordinal'],n=r['n'],pravilo=r['pravilo'],
                           card_reference_id=r['card_reference_id'],card_status=card,
                           amendment_reference_id=amend,amendment_status=amendment,version_status=status))
    return output
