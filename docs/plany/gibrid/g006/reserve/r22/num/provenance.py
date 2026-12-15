"""Frozen object whitelist and reproducibility barriers, never executes paths."""
from numeric import digest

def freeze_objects(objects):
    seen={}
    for key,sha in objects:
        key=tuple(key)
        assert key not in seen
        assert isinstance(sha,str) and len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
        seen[key]=sha
    return seen

def compare(expected,records):
    assert len(records)==len(expected),'missing or extra signed object'
    seen=set()
    for row in records:
        key=tuple(row['key'])
        assert key in expected and key not in seen
        seen.add(key)
        assert row['old_sha256']==expected[key]
        if row['status']=='REPRODUCED_SYNTHETIC':
            assert row['reproduced_sha256']==expected[key]
        else:
            assert row['status']=='OLD_OBJECT_NOT_REPRODUCIBLE' and row.get('reason')
    assert seen==set(expected)
    return True
