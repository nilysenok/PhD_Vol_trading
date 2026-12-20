"""Run the original generated C131 pair, with strict clone and local evidence."""
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time

from check import GIB, META, VOLUME, clone, free, require, sha, sync_dir

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
SOURCE = PROJECT.parent / "PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi"


def run(kind, output, keep):
    require(kind in {"cash", "positive"}, "generated scenarios only")
    sys.path.insert(0, str(SOURCE))
    import c131_integration as integration
    import c131_stage as stage
    from c131_budget import Budget
    from c131_compare import compare_analysis, compare_views
    from c131_storage import Writer

    class StrictWriter(Writer):
        def __init__(self, path, budget):
            def strict_clone(source, target):
                clone(source, target)
                return True
            super().__init__(path, budget, clone=strict_clone)

    sources = [Path(module.__file__).resolve() for module in (integration, stage)]
    sources += [SOURCE / n for n in ("c131_storage.py", "c131_budget.py",
                                     "c131_generated.py", "c131_compare.py",
                                     "analiz131_author.py", "analiz131_check.py")]
    context = {p.name: sha(p.read_bytes()) for p in sources}
    stage.Writer = StrictWriter
    with output.open("x") as stream:
        def emit(event, **fields):
            stream.write(json.dumps(dict(event=event, **fields), sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

        folder = None
        start = time.monotonic()
        try:
            emit("START", kind=kind, source=context, runner=sha(Path(__file__).read_bytes()))
            require(free(VOLUME) >= 3 * GIB + 3 * META, "initial volume reserve")
            folder = Path(tempfile.mkdtemp(prefix="c131-exact-wave-", dir=VOLUME))
            emit("WORKSPACE", path=str(folder))
            bases = []
            for index, role in enumerate(("author", "independent")):
                base = folder / role
                pending = GIB if index == 0 else 0
                require(free(folder) >= GIB + pending + 2 * META, "role creation reserve")
                base.mkdir()
                sync_dir(folder)
                budget = Budget(base, pending=pending)
                integration.generate(budget, kind, role)
                integration.analyse(budget, kind, role)
                inventory = budget._tree()
                files = {str(p.relative_to(base)): {"bytes": entry[1], "sha256": entry[2]}
                         for p, entry in inventory.items() if entry[1] is not None}
                counts = {name: sum(p.startswith(name + "/") and p.endswith(".parquet")
                                    for p in files) for name in ("selected", "analysis")}
                require(counts == {"selected": 217, "analysis": 15}, "wrong table count")
                emit("ROLE", role=role, files=files, counts=counts, charged=budget.charged,
                     observed=budget.observed, logical=sum(item["bytes"] for item in files.values()),
                     available=free(base), dirs=len(inventory) - len(files))
                bases.append((base, role, kind))
            books = compare_views(*(integration.saved(*params) for params in bases))
            analysis = compare_analysis(*(integration.read_analysis(base, scenario, role) for base, role, scenario in bases))
            require({p.name: sha(p.read_bytes()) for p in sources} == context, "source changed")
            emit("PASS", books=books, analysis=analysis, elapsed=time.monotonic() - start,
                 peak_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if not keep:
                shutil.rmtree(folder)
                sync_dir(VOLUME)
        except (Exception, KeyboardInterrupt) as err:
            emit("STOP", reason=repr(err), retained=str(folder) if folder else None)
            raise


if __name__ == "__main__":
    require(len(sys.argv) == 3 or (len(sys.argv) == 4 and sys.argv[3] == "--keep"),
            "usage: wave.py cash|positive report.jsonl [--keep]")
    report = Path(sys.argv[2]).resolve()
    require(report.parent == HERE and report.suffix == ".jsonl", "local proof only")
    run(sys.argv[1], report, len(sys.argv) == 4)
