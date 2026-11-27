"""Сверка sha256 всех файлов из DELIVERY_MANIFEST.json, пути которых есть в списке клонирования (k2_n3_kloniruemye.tsv)."""
import glob, hashlib, json, os, sys

ROOT = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading"
os.chdir(ROOT)
kopii = {l.split("\t")[3].rstrip("\n") for l in open(sys.argv[1]) if not l.startswith("sha256")}
n = bad = 0
for m in glob.glob("docs/otchety/*/DELIVERY_MANIFEST.json"):
    base = os.path.dirname(m)
    for rel, sha in json.load(open(m))["hashes"].items():
        for p in (os.path.join(base, rel), rel):
            if p in kopii:
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                n += 1
                if h != sha:
                    bad += 1
                    print("BAD", p)
                break
print(f"сверено {n}, расхождений {bad}")
sys.exit(1 if bad else 0)
