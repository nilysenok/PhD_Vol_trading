"""Static source evidence only: no panels, no project imports, no forecast reader."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EVIDENCE = {
    'models_v2/gl3v/gibrid/own_lj_prod_driver.py': ('provider.origins', 'exogenous query calendar'),
    'docs/plany/gibrid/own_lj_production/PASPORT.md': ('source provider',),
    'models_v2/gl3v/gibrid/own_lj_core.py': ('frame.date', 'unique()'),
    'models_v2/gl3v/gibrid/screen591.py': ('2016-12-31', '2018-12-31', 'development only'),
    'models_v2/gl3v/gibrid/bv558.py': ('def matrix(end)',),
    'models_v2/gl3v/gibrid/krug39_41_core.py': ('matrica_234_period2.parquet',),
}


def result():
    files = {}
    for relative, snippets in EVIDENCE.items():
        path = ROOT / relative
        raw = path.read_bytes()
        text = raw.decode('utf-8')
        for snippet in snippets:
            assert snippet in text, (relative, snippet)
        if relative.endswith('.py'):
            ast.parse(text)
        files[relative] = hashlib.sha256(raw).hexdigest()
    return dict(status='STOP_MORNING_QUERY_AXIS_UNKNOWN', concrete_provider_proved=False,
                metadata_projections=0, raw_numeric_reads=0, closed_payload_reads=0,
                final_admission=False, source_code_sha256=files)


if __name__ == '__main__':
    value = result()
    assert value == json.loads((HERE / 'RESULT.json').read_text())
    print('PASS: static evidence bound; STOP retained; metadata/numeric/final reads=0')
