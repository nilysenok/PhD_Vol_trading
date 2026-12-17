"""Readonly metadata and source-only adapter contract acceptance."""
import json
from pathlib import Path
import subprocess
import sys
import pyarrow.csv as pc

HERE = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(HERE / 'metadata.py'), '--check'], check=True)
contract = json.loads((HERE / 'ADAPTER_CONTRACT.json').read_text())
assert contract['actual_final_read_allowed'] is False
assert contract['qualified_six_of_six'] is False
assert contract['closed_refit_allowed'] is False
assert not contract['payload_columns_read']
saved = json.loads((HERE / 'xgb_selection_metadata.json').read_text())
source = HERE.parents[3] / saved['source']
# CSV conversion projects only identifiers; result/score columns never decode.
table = pc.read_csv(source, parse_options=pc.ParseOptions(delimiter=';'),
                    convert_options=pc.ConvertOptions(include_columns=saved['columns_read']))
assert table.to_pydict() == saved['metadata']
assert saved['columns_read'] == ['h', 'stupen', 'forma']
print('PASS: exact XGB version metadata; final read/refit/qualification false')
