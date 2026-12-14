"""One immutable journal per authorized generated wave. Synthetic only."""
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
import traceback

import numpy
import pandas
import pyarrow
from c104_provenance import source_closure
from c131_budget import ensure, checked_bytes, digest
from c131_integration import pair
from c131_stage import HERE, packed


def versions():
    root = HERE.parents[3]
    sources = []
    for path,pattern in ((HERE,'c131*.py'),(HERE,'analiz131*.py'),
                         (root/'tests/diap','test_*131*.py'),
                         (HERE.parent/'kartochki','*C131*.md'),
                         (HERE,'revision_time*.md'),(HERE,'c131*api.md')):
        sources.extend(path.glob(pattern))
    sources.extend([HERE.parent/'celi_chestnyj.csv',HERE/'c131_generated_descriptors.json'])
    sources.extend([HERE/'revision_proposal_time.md',HERE.parent/'zadaniya/C131_PIPELINE.md'])
    sources = source_closure(sources,folders=[HERE,root/'scripts/diap',root/'tests/diap'])
    files = {str(f.relative_to(root)):digest(checked_bytes(f)) for f in sources}
    return dict(python=platform.python_version(),pandas=pandas.__version__,numpy=numpy.__version__,
                arrow=pyarrow.__version__,sources=files)


def proof(path,kind):
    path = Path(path)
    ensure(kind in ('cash','positive') and path.parent==HERE.parent/'state'
           and path.name.startswith('c131_synthetic_'+kind+'_'),'Generated proof only')
    start = time.monotonic()
    with path.open('xb',buffering=0) as f:
        def record(item):
            b = packed(item)
            ensure(f.write(b)==len(b),'Proof write')
            os.fsync(f.fileno())
        record(dict(status='START',kind=kind,scope='generated_only'))
        try:
            before = versions()
            record(dict(status='FROZEN',context=before,commit=subprocess.check_output(
                ['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()))
            result = pair(kind,lambda info:record(dict(status='ROLE' if 'role' in info else 'TEMP',**info)))
            ensure(versions()==before,'Source or environment changed')
            record(dict(status='SUCCESS',result=result,elapsed=time.monotonic()-start,
                        peak_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        context_sha256=digest(packed(before))))
        except BaseException as e:
            record(dict(status='INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',
                        elapsed=time.monotonic()-start,error=type(e).__name__,reason=str(e),
                        trace=traceback.format_exc()))
            raise
    print(json.dumps(result,sort_keys=True))
