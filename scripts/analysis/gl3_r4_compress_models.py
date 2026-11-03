"""Losslessly compress this round's own model files; verify before unlinking."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/regen/gl3_r4'
TAB=ROOT/'docs/tables/gl3_r4'


def main():
    folders=[OUT/'models',OUT/'before_h22_rate_fix/models']
    for folder in folders:
        for p in sorted(folder.glob('*.txt')):
            raw=p.read_bytes();compressed=gzip.compress(raw,compresslevel=6,mtime=0)
            target=p.with_suffix('.txt.gz')
            assert not target.exists()
            target.write_bytes(compressed)
            assert gzip.decompress(target.read_bytes())==raw
            # Reversible storage conversion: the verified original bytes remain
            # recoverable from target, including in archived attempted models.
            p.unlink()
    rows=[]
    for folder in folders:
        for p in sorted(folder.glob('*.txt.gz')):
            payload=p.read_bytes();raw=gzip.decompress(payload)
            rows.append(dict(original_path=str(p.with_suffix('').relative_to(ROOT)),
                             stored_path=str(p.relative_to(ROOT)),original_bytes=len(raw),stored_bytes=len(payload),
                             original_sha256=hashlib.sha256(raw).hexdigest(),stored_sha256=hashlib.sha256(payload).hexdigest()))
    assert len(rows)==510
    stats=dict(models=len(rows),original_bytes=sum(r['original_bytes'] for r in rows),
               stored_bytes=sum(r['stored_bytes'] for r in rows),lossless_verified=True,files=rows)
    (TAB/'model_storage.json').write_text(json.dumps(stats,indent=2))
    print({k:v for k,v in stats.items() if k!='files'})


if __name__=='__main__':main()
