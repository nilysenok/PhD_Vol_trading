"""REB G1: скрипты REB не импортируют tab3, fig4, svod, stat, common.m17*, kal, t2tab, t2019 и не читают запрещённые пути."""
import ast
import os
import re
import sys

BANNED_MOD = ["tab3", "fig4", "svod", "stat", "kal", "t2tab", "t2019", "models_v2", "m17", "gl3v"]
BANNED_PATH = ["test_locked", "data/fwd", ".env", "models_v2/gl3v/tab3", "models_v2/gl3v/fig4", "models_v2/gl3v/svod",
               "models_v2/gl3v/stat", "models_v2/gl3v/common", "models_v2/gl3v/kal", "models_v2/gl3v/t2tab",
               "models_v2/gl3v/t2019"]


def scan(folder):
    bad, n = [], 0
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".py") or fn.startswith("explore") or fn in ("peek.py", "show_diff.py"):
            continue
        n += 1
        src = open(os.path.join(folder, fn), encoding="utf-8").read()
        tree = ast.parse(src)
        for nd in ast.walk(tree):
            mods = []
            if isinstance(nd, ast.Import):
                mods = [a.name for a in nd.names]
            elif isinstance(nd, ast.ImportFrom):
                mods = [nd.module or ""]
            for m in mods:
                parts = re.split(r"[.]", m)
                if any(p in BANNED_MOD for p in parts):
                    bad.append((fn, "import", m))
            if isinstance(nd, ast.Constant) and isinstance(nd.value, str):
                for b in BANNED_PATH:
                    if b in nd.value and fn not in ("imports_check.py", "inputs_check.py"):
                        bad.append((fn, "path", nd.value[:60]))
    return n, bad


def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    n, bad = scan(folder)
    print("скриптов %d, запрещённых импортов и путей %d" % (n, len(bad)))
    for b in bad:
        print(b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
