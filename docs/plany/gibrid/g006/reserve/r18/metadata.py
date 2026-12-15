"""Published metadata only. Never hashes/opens historical forecast containers."""
from pathlib import Path
import gzip,json,hashlib
HERE=Path(__file__).resolve().parent
R17=HERE.parent/'r17'


def published_lock():
    source=json.loads((R17/'R17_SOURCE_LOCK.json').read_text())
    with gzip.open(R17/'out/FORECAST_SEAL.json.gz','rt') as f:sealed=json.load(f)
    published=json.loads((R17/'PREPARE_CHECK.json').read_text())
    seal_bytes=(R17/'out/FORECAST_SEAL.json.gz').read_bytes() # Tiny published metadata, no rows.
    if hashlib.sha256(seal_bytes).hexdigest()!=published['forecast_seal_sha']:raise ValueError('published R17 seal metadata')
    source.update(card_commit='4cb8c60a4',status='PUBLISHED_METADATA_ONLY_NO_HISTORY',version=2,
                  working_columns=['ticker','date','rv','jump'],SHA_columns=['ticker','date','rv','jump','bv'],
                  R17_replay=dict(seal_path='g006/reserve/r17/out/FORECAST_SEAL.json.gz',
                      seal_sha256=published['forecast_seal_sha'],forecast_path='g006/reserve/r17/out/forecasts.csv.gz',
                      forecast_sha256=sealed['forecasts.csv.gz']))
    if len(source['selected_matrices'])!=54 or len(source['normalized_S01'])!=34:raise ValueError('metadata scope')
    return source


if __name__=='__main__':
    with (HERE/'R18_SOURCE_LOCK.json').open('x') as f:json.dump(published_lock(),f,indent=2);f.write('\n')
    print('Published metadata only: no historical matrices or observations opened')
