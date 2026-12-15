"""Pinned old-object check. No paths or commands accepted from a manifest."""
from portable import digest,Stop


def verify_registry(expected,observed):
    if set(expected)!=set(observed):
        raise Stop('old object key set differs')
    for key in expected:
        if not isinstance(key,tuple) or not all(isinstance(v,(str,int)) for v in key):
            raise Stop('invalid old object key')
        if expected[key]!=digest(observed[key]):
            raise Stop('old object SHA differs: '+str(key))
    return [dict(key=list(key),original_sha256=expected[key],reproduced_sha256=digest(observed[key]),
                 status='REPRODUCED_SYNTHETIC_OLD_OBJECT') for key in sorted(expected)]
