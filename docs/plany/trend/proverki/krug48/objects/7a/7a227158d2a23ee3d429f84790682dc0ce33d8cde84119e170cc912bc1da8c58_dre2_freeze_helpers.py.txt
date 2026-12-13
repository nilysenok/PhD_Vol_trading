"""Тестировщик FRZT (Ж-301/302): помощники для `tests/test_dre2_freeze*.py`. Тестов здесь нет. Сети нет; боевые `FREEZE_r3.json`, `data/dre_fwd`, `data/fwd2` не читаются и не пишутся.

- `tmp_proj()` — синтетический проект (модули с импортом в функции, по литералу пути, `import_module`, относительным; эталонная карта, файл `need`) во временном каталоге;
- `rooted(mod, root)` — подменяет `ROOT`/`KARTA` модуля заморозки (боевого или мутанта) и ставит `need` самопроверки; `trace(root)` — честная трасса `--check-arx` (словарь);
- `strict` — любой сбой проверки = AssertionError (чтобы `assert_caught` ловил мутанта и по отказу).
"""
import contextlib
import functools
import os
import shutil
import tempfile
from pathlib import Path

from dre2_helpers import IO, ROOT  # noqa: F401
from models_v2.s19 import dre2_freeze as FZ  # noqa: F401
from models_v2.s19 import dre2_run as R  # noqa: F401

SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/frzt")
SCRATCH.mkdir(parents=True, exist_ok=True)
os.environ["DRE2_MUT_DIR"] = str(SCRATCH)
OTK, H0 = FZ.OTK, "0" * 64
NEED = "data/need.bin"
TREE = {
    "models_v2/s19/a.py": "import importlib\nfrom importlib import import_module\n\n\ndef f():\n    import lib.b\n\n\ndef g():\n    from lib import rel\n\n\nimportlib.import_module('lib.d')\nimport_module('lib.d2')\nSPEC = 'lib/c.py'\n",
    "models_v2/s19/dre2_freeze.py": "X = 1\n",
    OTK: "from lib import h\n",
    "lib/__init__.py": "", "lib/b.py": "B = 1\n", "lib/c.py": "C = 1\n", "lib/d.py": "D = 1\n", "lib/d2.py": "D2 = 1\n", "lib/h.py": "H = 1\n", "lib/e.py": "E = 1\n",
    "lib/f.py": "x = 1\n", "lib/rel.py": "def r():\n    from . import e\n    from .f import x\n", "lib/g.py": "G = 1\n", "lib/gen.py": "GEN = 1\n", "lib/orphan.py": "O = 1\n",
    "data/art.bin": "art", "data/read.csv": "r", NEED: "need", "data/out.csv": "o", "data/fwd2/x.parquet": "p", "data/dre_fwd/y.json": "{}",
    "docs/otchety/harj_struct/DRE/FREEZE_r3.json": "{}",
}
KARTA_MD = "## 4. карта\n```\n%s models_v2/s19/a.py\n%s lib/b.py\n```\n```\n%s data/art.bin\n```\n## 5. дальше\n" % (H0, H0, H0)
CLOSURE = {"models_v2/s19/a.py", OTK, "lib/__init__.py", "lib/b.py", "lib/rel.py", "lib/e.py", "lib/f.py", "lib/d.py", "lib/d2.py", "lib/c.py", "lib/h.py"}
FILES = CLOSURE | {"models_v2/s19/dre2_freeze.py", "lib/g.py"}
ARTS = {"data/art.bin", "data/read.csv", NEED}
EXCLUDED = ["data/dre_fwd/y.json", "data/fwd2/x.parquet", "docs/otchety/harj_struct/DRE/FREEZE_r3.json"]


def strict(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except AssertionError:
            raise
        except BaseException as e:  # включая Refusal (SystemExit): неожиданный отказ — тоже провал проверки
            raise AssertionError("неожиданный сбой %r" % (e,)) from None
    return w


@contextlib.contextmanager
def tmp_proj():
    d = Path(tempfile.mkdtemp(prefix="frzt_"))
    try:
        for rel, txt in TREE.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        (d / "karta.md").write_text(KARTA_MD, encoding="utf-8")
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def rooted(mod, root, need=(NEED,)):
    old, orig = (mod.ROOT, mod.KARTA, mod.selfcheck), mod.selfcheck
    mod.ROOT, mod.KARTA = Path(root), Path(root) / "karta.md"
    mod.selfcheck = lambda *a: orig(*a, need=list(need))
    try:
        yield
    finally:
        mod.ROOT, mod.KARTA, mod.selfcheck = old


def trace(root, drop=(), extra_read=(), extra_write=()):
    r = Path(root)
    read = ["data/read.csv", "data/art.bin", NEED, "data/fwd2/x.parquet", "data/dre_fwd/y.json", "docs/otchety/harj_struct/DRE/FREEZE_r3.json", "data/out.csv", "lib/g.py", "lib/c.py", "lib/gen.py"]
    return {"read": [str(r / p) for p in read if p not in drop] + [str(SCRATCH / "q.py"), "/usr/lib/python3/x.py"] + list(extra_read),
            "write": [str(r / "data/out.csv"), str(r / "lib/gen.py")] + list(extra_write), "seconds": 0.0}
