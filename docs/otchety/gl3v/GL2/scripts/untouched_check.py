"""G9: входы не изменены (git и sha), правка только в GL2/; build --check ничего не пишет."""
import hashlib
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402


def snapshot():
    out = {}
    for root, _, files in os.walk(lib.GL2):
        for n in files:
            p = os.path.join(root, n)
            if "__pycache__" in p or ".pytest_cache" in p:
                continue
            with open(p, "rb") as f:
                out[p] = (hashlib.sha256(f.read()).hexdigest(), os.stat(p).st_mtime_ns)
    return out


def changed_inputs():
    st = subprocess.run(["git", "-C", lib.COPY, "status", "--porcelain", "--"] + list(lib.PIN), capture_output=True, text=True).stdout
    return [ln for ln in st.splitlines() if ln.strip()]


def check():
    ch = changed_inputs()
    bad = [lib.sha(p)[:16] for p, pin in lib.PIN.items() if lib.sha(p)[:16] != pin]
    before = snapshot()
    rc = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build.py"), "--check"], capture_output=True, text=True)
    after = snapshot()
    wrote = [p for p in after if before.get(p) != after[p]] + [p for p in before if p not in after]
    return ch, bad, wrote, rc


if __name__ == "__main__":
    ch, bad, wrote, rc = check()
    print("изменённых файлов вне GL2/: %d%s; sha входов расходится: %d; --check записал %d файлов (код возврата %d: %s)" % (
        len(ch) + len(bad), (" (" + "; ".join(ch) + ")") if ch else "", len(bad), len(wrote), rc.returncode, rc.stdout.strip()))
    sys.exit(1 if ch or bad or wrote or rc.returncode else 0)
