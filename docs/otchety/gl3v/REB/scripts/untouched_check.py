"""REB G8: выпускные файлы не изменены проверкой — git сверка рабочей копии с HEAD вне REB/ + sha выпускных CSV рисунков из задания."""
import hashlib
import subprocess
import sys

import reb_lib as L

FIG_SHA16 = {"3.1": "fb7e9a331691269c", "3.2": "a704453a4a7ecb36", "3.3": "d091fae759f90242", "3.4": "b3e46ab7e50d9ae8",
             "3.5": "6f59504a91544852", "3.6": "f8c562a422536557", "3.7": "04f2e4872844a7ca", "3.8": "0646d20bc696c610",
             "3.9": "d6de1adde8594892"}


def main():
    r = subprocess.run(["git", "-C", L.ROOT, "status", "--porcelain", "--", "docs/otchety/gl3v/TAB", "docs/otchety/gl3v/FIG", "docs/otchety/gl3v/SVOD",
                        "docs/otchety/gl3v/FIX", "docs/otchety/gl3v/DISS", "docs/otchety/gl3v/STAT"],
                       capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    out_reb = [l for l in lines if "docs/otchety/gl3v/REB/" in l]
    vne = [l for l in lines if "docs/otchety/gl3v/REB/" not in l]
    bad_sha = []
    for k, v in FIG_SHA16.items():
        s = hashlib.sha256(open(L.GL + "FIG/FIG_ITOG_%s.csv" % k, "rb").read()).hexdigest()
        if not s.startswith(v):
            bad_sha.append((k, s[:16], v))
    print("изменённых файлов вне REB/: %d; записей в REB/: %d; sha рисунков не совпало: %d" % (len(vne), len(out_reb), len(bad_sha)))
    for l in vne[:20]:
        print(l)
    for b in bad_sha:
        print(b)
    sys.exit(1 if vne or bad_sha else 0)


if __name__ == "__main__":
    main()
