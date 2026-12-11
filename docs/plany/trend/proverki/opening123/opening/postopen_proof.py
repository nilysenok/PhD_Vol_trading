"""Prepared read-only CSV/byte proof. No source imports or numerical metrics."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
DOC=ROOT/'docs/plany/trend'
CEL=DOC/'cel'
S3='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
S4='S4-H4-p40-m3-L-f0+ove20q50+mf100e50+hDN50+ch126a63top3wS50+dv'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def decode(raw):
    reader=csv.reader(io.StringIO(raw.decode('utf-8'),newline=''))
    lines=list(reader)
    assert lines and len(set(lines[0]))==len(lines[0]), 'missing/duplicate CSV header'
    assert all(len(r)==len(lines[0]) for r in lines[1:]), 'malformed CSV'
    return lines[0],lines[1:]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--go',action='store_true')
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    assert args.go, 'PREPARED ONLY; separate parent postopen-proof GO required'
    assert Path('/tmp').resolve() in args.output.resolve().parents
    manifest=json.loads(args.manifest.read_text())
    assert manifest['names']==[S3,S4] and manifest['opening_before']==122
    assert {'vorota.csv','vorota_k.csv','vorota_bd.csv','vorota_dop.csv'} <= {
        r['relative_to_cel'] for r in manifest['csv_snapshots']}, 'missing old CSV snapshot'
    records=[];errors=[];reviews=[]
    expected_delta={'vorota.csv':1,'vorota_k.csv':3,'vorota_bd.csv':3,'vorota_dop.csv':1}
    for record in manifest['csv_snapshots']:
        oldpath,path=Path(record['snapshot']),Path(record['canonical'])
        assert CEL in path.parents and sha(oldpath)==record['sha256']
        old,new=oldpath.read_bytes(),path.read_bytes()
        oh,orr=decode(old);nh,nrr=decode(new)
        header_exact=oh==nh
        prefix=new.startswith(old)
        old_semantic_exact=header_exact and nrr[:len(orr)]==orr
        addition=nrr[len(orr):] if old_semantic_exact else []
        item={'path':str(path),'old_sha256':record['sha256'],'new_sha256':sha(path),
              'old_byte_prefix_exact':prefix,'header_exact':header_exact,
              'old_semantic_rows_exact':old_semantic_exact,'added_rows':len(addition)}
        name=record['relative_to_cel']
        if not header_exact or not old_semantic_exact:
            differences=[]
            for i,(a,b) in enumerate(zip(orr,nrr),2):
                if a!=b:differences.append({'line':i,'old':a,'new':b})
            item['semantic_differences']=differences
            item['old_header'],item['new_header']=oh,nh
            errors.append(name+': old header/rows changed')
        elif name in expected_delta:
            if len(addition)!=expected_delta[name]:errors.append(name+': unexpected row count')
            for row in addition:
                r=dict(zip(nh,row))
                if (r.get('num'),r.get('s3'),r.get('s4'))!=('123',S3,S4):
                    errors.append(name+': added identity mismatch')
            if name in ('vorota_k.csv','vorota_bd.csv'):
                if {dict(zip(nh,r)).get('period') for r in addition}!={'2022_2026','2022_2025','2026'}:
                    errors.append(name+': unexpected periods')
            if not prefix:
                if name=='vorota_dop.csv':
                    item['status']='REWRITE_REQUIRES_REVIEW'
                    reviews.append(name+': exact semantics but physical rewrite; STOP before acceptance')
                else:errors.append(name+': old byte prefix changed')
        elif name=='ustoj_prosmotry.csv':
            if not prefix or len(addition)>2:errors.append(name+': unexpected journal write')
            keys={(dict(zip(oh,r)).get('param'),dict(zip(oh,r)).get('strat'),dict(zip(oh,r)).get('name')) for r in orr}
            for row in addition:
                r=dict(zip(nh,row));key=(r.get('param'),r.get('strat'),r.get('name'))
                if not str(r.get('param','')).startswith('Л35:') or key in keys:
                    errors.append(name+': unexpected/duplicate view')
                keys.add(key)
        elif old!=new:errors.append(name+': protected CSV changed')
        records.append(item)
    allowed={str(CEL/n) for n in (*expected_delta,'ustoj_prosmotry.csv')}
    allowed.update(str(DOC/n) for n in ('CEL_SVOD.md','CEL_ITOG3.md','CEL_CELI17.md'))
    protected_bad=[p for p,h in manifest['protected_sha256'].items()
                   if p not in allowed and (not Path(p).is_file() or sha(Path(p))!=h)]
    errors.extend('protected change: '+p for p in protected_bad)
    known={r['canonical'] for r in manifest['csv_snapshots']}
    errors.extend('unexpected new CSV: '+str(p) for p in CEL.rglob('*.csv') if str(p) not in known)
    expected={n+s for n in (S3,S4) for s in ('.parquet','.zach.parquet')}
    expected.update(n[:-3]+'.parquet' for n in (S3,S4))
    got={str(p.relative_to(CEL/'vorota'/'123')) for p in (CEL/'vorota'/'123').rglob('*') if p.is_file()}
    if got!=expected:errors.append('saved123 filenames differ from expected six')
    old_scientific={p for p in manifest['protected_sha256']
                    if CEL in Path(p).parents and Path(p).suffix in ('.json','.parquet')}
    allowed_new={str(CEL/'vorota'/'123'/n) for n in expected}
    actual_scientific={str(p) for p in CEL.rglob('*')
                       if p.is_file() and p.suffix in ('.json','.parquet')}
    errors.extend('unexpected new JSON/parquet: '+p
                  for p in sorted(actual_scientific-old_scientific-allowed_new))
    result={'status':'FAIL' if errors else 'REWRITE_REQUIRES_REVIEW' if reviews else 'PASS',
            'manifest_sha256':sha(args.manifest),'csv_checks':records,
            'errors':errors,'review_required':reviews,'scientific_imports':0,'metrics_recomputed':0}
    with args.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','errors','review_required')},ensure_ascii=False))
    raise SystemExit(1 if errors else 3 if reviews else 0)


if __name__=='__main__':main()
