"""Bind independent K839 stage verdicts to the signed current input bundle."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

BASE=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent


def main():
    inputs=json.loads((OUT/'input_validation.json').read_text())
    nuisance=json.loads((OUT/'nuisance_validation.json').read_text())
    native=json.loads((OUT/'native_validation.json').read_text())
    schema=json.loads((OUT/'schema_validation.json').read_text())
    assert all(v['passed'] for v in (inputs,nuisance,native,schema))
    assert len(inputs['banks'])==len(inputs['queries'])==18
    assert len(nuisance['files'])==18 and nuisance['head_values']==385050
    assert len(native['files'])==54 and native['forecast_values']==462060
    assert native['end_to_end_from_own_H'] and native['max_relative_error']<=1e-11
    assert len(native['gates'])==6 and all(row['passed']==1 for row in native['gates'])
    manifest_path=BASE/'early_836/manifest.json';manifest=json.loads(manifest_path.read_text())
    paths=sorted((BASE/'early_836').glob('*.npz'));assert len(paths)==108
    hashes={};fitted=0
    for path in paths:
        assert path.stem in manifest
        description=manifest[path.stem]
        with np.load(path) as a:
            assert set(a.files)==set(description)
            for name in a.files:
                array=a[name];expected=description[name]
                assert list(array.shape)==expected['shape'] and str(array.dtype)==expected['dtype']
                assert sha256(array.tobytes()).hexdigest()==expected['sha256']
            if 'fitted' in a.files:fitted+=int(a['fitted'].sum())
        hashes[path.name]=sha256(path.read_bytes()).hexdigest()
    assert fitted==native['fitted']==4860
    reports={name:sha256((OUT/name).read_bytes()).hexdigest() for name in ('input_validation.json','nuisance_validation.json','native_validation.json','schema_validation.json')}
    result=dict(passed=True,files=54,input_banks=18,input_queries=18,nuisance_files=18,nuisance_values=385050,
        fitted=4860,forecast_values=462060,max_relative_error=native['max_relative_error'],gates=native['gates'],
        source_horizon_passed=True,end_to_end_from_own_H=True,unknown_schema_passed=True,
        manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),stage_report_sha256=reports,
        card_sha256=sha256((BASE/'kartochki/K839_krug836.md').read_bytes()).hexdigest(),input_npz_sha256=hashes)
    (OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: 18 banks,18 queries,18 nuisances,54 native;4860 fitted;462060 forecasts;6/6 gates')


if __name__=='__main__':main()
