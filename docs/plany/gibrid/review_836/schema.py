"""Independent proof that the unknown-input schema correction changed no model."""
from pathlib import Path
import json
import numpy as np

BASE=Path(__file__).resolve().parents[1]


def main():
    paths=sorted(p for p in (BASE/'early_836').glob('*.npz') if not p.name.startswith(('bank_','query_','nuisance_')))
    assert len(paths)==54;unknown=0
    for path in paths:
        with np.load(path) as a,np.load(BASE/'deep_836/STOP_SCHEMA0'/path.name) as old:
            known=a['query_Hknown']
            np.testing.assert_array_equal(a['raw_query'][known],old['raw_query'][known])
            assert np.isnan(a['raw_query'][~known]).all()
            for name in ('normalizer_center','normalizer_scale','normalizer_range','train_X','beta','forecasts'):
                np.testing.assert_array_equal(a[name],old[name])
            unknown+=int((~known).sum())
    result=dict(files=len(paths),unknown_query_name_rows=unknown,known_raw_equal=True,normalizers_beta_forecasts_equal=True,passed=True)
    Path(__file__).with_name('schema_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
