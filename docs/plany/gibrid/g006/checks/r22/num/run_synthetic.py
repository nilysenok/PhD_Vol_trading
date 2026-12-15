"""Only a built-in artificial fixture; deliberately no historical CLI."""
from pathlib import Path
import argparse
import hashlib
import json
import resource
import time
import traceback
from portable import digest,Stop
from exporter import refine
from writer import Writer
from fixture import day
from integrity import verify_registry


def run(path):
    wall=time.monotonic();cpu=time.process_time()
    writer=Writer(path)
    seen={};all_keys=set();keys_expected=set();technical=[]
    try:
        for kind in ['cold','dependent','positive']:
            frame=day(kind)
            values,failures=refine(frame)
            technical.append(dict(day=frame['s'],refinements=failures))
            old={('synthetic',frame['s'],r['policy']):r for r in values['certificates']}
            pins={key:digest(value) for key,value in old.items()}
            # This tests the mechanism only, not reproduction of an historical object.
            for record in verify_registry(pins,old):
                writer.put('provenance',record)
            expected={(frame['branch'],frame['block'],frame['s'],p)
                      for p in ['D','C','DC','U','UP','UV','UC','S','SM','SF','SG']
                      if values['daily'][0]['policy_status'][p]['status']=='ready'}
            keys_expected|=expected
            for record in values['certificates']:
                key=tuple(record[k] for k in ['branch','block','s','policy'])
                if key in all_keys:
                    raise Stop('duplicate certificate key')
                all_keys.add(key)
            for typ,records in values.items():
                for record in records:
                    if typ in ['models','training']:
                        key=(typ,record['cut'],record['ticker'],record.get('model'))
                        sha=digest(record)
                        if key in seen:
                            if seen[key]!=sha:
                                raise Stop('same-cut parameters changed')
                            continue
                        seen[key]=sha
                    writer.put(typ,record)
        if all_keys!=keys_expected:
            raise Stop('certificate key composition changed')
        manifest=writer.close('PASS_SYNTHETIC_NUM_EXPORT')
        metrics=dict(wall_seconds=time.monotonic()-wall,cpu_seconds=time.process_time()-cpu,
            rss_platform_raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            compressed_bytes=sum((writer.path/n).stat().st_size for n in manifest['files']),
            counts=manifest['counts'],refinements=technical,artificial_only=True,E_openings=0)
        with (writer.path/'RESOURCE.json').open('x') as stream:
            json.dump(metrics,stream,indent=2)
        files={str(p.relative_to(writer.path)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in writer.path.iterdir() if p.is_file()}
        with (writer.path/'FREEZE.json').open('x') as stream:
            json.dump(dict(status='SYNTHETIC_ONLY',files=files),stream,indent=2)
        print(json.dumps(metrics,indent=2))
    except BaseException:
        (writer.path/'STOP_INITIAL.txt').write_text(traceback.format_exc())
        writer.close('STOP_PRESERVED_PARTIAL_SYNTHETIC')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--synthetic-only',action='store_true',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    run(Path(args.out))
