from hashlib import sha256
import json
import pytest

import pin_1734 as pin


def sample(root):
    (root / 'selected').mkdir()
    raw = b'{"input_proof":{},"selected_refs":{}}'
    for name in ('inputs.json', 'selected/manifest.json'):
        (root / name).write_bytes(raw + b'\n')
    doc = dict(V_permission=False, actual_calls=22, config_sha256=pin.CONFIG,
               inputs_sha256=sha256(raw).hexdigest(), new_hypotheses=0, not_run=[],
               records={'opaque': 0}, role='independent')
    payload = json.dumps(doc, sort_keys=True, separators=(',', ':')).encode() + b'\n'
    (root / 'result.json').write_bytes(payload)
    return sha256(payload).hexdigest()


def test_receipt(tmp_path):
    root = tmp_path.resolve()
    expected = sample(root)
    out = root / 'receipt'
    pin.receipt(out, root, expected)
    start, passed = map(json.loads, out.read_text().splitlines())
    assert start['event'] == 'START' and passed['event'] == 'PASS'
    assert passed['inputs_sha256'] == passed['manifest_sha256'] != passed['canonical_sha256']
    with pytest.raises(FileExistsError):
        pin.receipt(out, root, expected)


@pytest.mark.parametrize('bad', ['manifest', 'forged', 'link', 'tail'])
def test_tampering(tmp_path, bad):
    root = tmp_path.resolve()
    expected = sample(root)
    out = root / 'receipt'
    if bad == 'tail':
        with (root / 'result.json').open('ab') as stream:
            stream.write(b'0')
    elif bad == 'link':
        (root / 'selected/manifest.json').rename(root / 'saved')
        (root / 'selected/manifest.json').symlink_to(root / 'saved')
    else:
        fake = b'{"input_proof":{"a":1},"selected_refs":{}}\n'
        (root / 'selected/manifest.json').write_bytes(fake)
        if bad == 'forged':
            (root / 'inputs.json').write_bytes(fake)
    with pytest.raises(ValueError):
        pin.receipt(out, root, expected)
    assert [json.loads(x)['event'] for x in out.read_text().splitlines()] == ['START', 'ERROR']
