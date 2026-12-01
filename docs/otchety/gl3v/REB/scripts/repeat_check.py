"""REB G9: sha скриптов в scratchpad равны sha копий в REB/scripts/; повторный запуск G4 и G5 даёт тот же вывод и те же файлы."""
import hashlib
import os
import subprocess
import sys

import reb_lib as L

SCR = os.path.dirname(os.path.abspath(__file__))
ORIG = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/reb"
LIST = ["reb_lib.py", "reb_core.py", "reb_old.py", "reb_t19.py", "reb_dm.py", "reb_ctx.py", "reb_cmp.py", "rebuild_tables.py",
        "rebuild_figs.py", "svod_check.py", "imports_check.py", "inputs_check.py", "versions_check.py", "mutants.py",
        "untouched_check.py", "repeat_check.py", "arith_check.py", "orig_vs_repro.py"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(script):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(SCR, script), "--check"], capture_output=True, text=True, env=env)
    files = {f: sha(L.REB + f) for f in ("REB_CELLS.csv", "DIFF.csv", "REB_FIG_CELLS.csv") if os.path.exists(L.REB + f)}
    return r.stdout, files


def main():
    bad = []
    n = 0
    for f in LIST:
        a, b = os.path.join(ORIG, f), os.path.join(SCR, f)
        if not os.path.exists(a):
            continue
        n += 1
        if sha(a) != sha(b):
            bad.append(f)
    same = True
    for s in ("rebuild_tables.py", "rebuild_figs.py"):
        o1, f1 = run(s)
        o2, f2 = run(s)
        if o1 != o2 or f1 != f2:
            same = False
            print("повтор отличается:", s)
    print("скриптов %d, sha %s; повтор %s" % (n, "совпали" if not bad else "НЕ совпали: %s" % bad, "побитно" if same else "ОТЛИЧАЕТСЯ"))
    sys.exit(1 if bad or not same else 0)


if __name__ == "__main__":
    main()
