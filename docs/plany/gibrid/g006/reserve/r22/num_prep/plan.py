"""Fixed own completed-S whitelist. Never mentions or reads unfinished 02."""
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
SOURCES=(
 ('E2016','own_S_E2016_04','3d33e0db1e58d9bb37c65a4506076160ca993449d9bc1c3819912e075f1d81ee'),
 ('E2018','own_S_E2018_03','a8cf30eb7609236756ac6ee02320c8c5f26f79b2cbb405cbc4e11aec0b76015b'))
KINDS=('issuance','labels','parameters','geometry','residuals')
FIELDS={
 'issuance':('branch','block','s','ticker','source_cut'),
 'labels':('branch','block','s','ticker','target_idx'),
 'parameters':('branch','block','cut','ticker','ready','coefficient_sha256'),
 'geometry':('branch','block','s'),
 'residuals':('branch','block','s','rule','rank','digits','score_sha256','certificate_sha256')}

def expected_blocks(branch):
    final=int(branch[1:]);blocks=[]
    for year in range(2015,final):
        blocks += [f'{year}Q{q}' for q in range(1,5)]
    return blocks+[str(final)]

def object_types(kind):
    return ('score','certificate') if kind=='residuals' else ('coarse_coefficients',) if kind=='parameters' else ()
