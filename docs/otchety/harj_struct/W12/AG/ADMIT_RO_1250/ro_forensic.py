"""Разбор `read_only: false` восстановленного допуска AG (18.11 10:53–12:50). Только чтение.
Какие файлы снимка `wag_fix_chk.snapshot` изменились между запуском (10:53:0x) и концом (12:50:21) и чем."""
import csv, datetime as dt, hashlib, json, subprocess
from pathlib import Path

ROOT = Path("/Users/nilysenok/Desktop/Старое/PhD_Vol_trading")
X = Path(__file__).parent
AGD = ROOT / "docs/otchety/harj_struct/W12/AG"
FIX = AGD / "FIX"
T0 = dt.datetime(2026, 11, 18, 10, 53, 0)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mt(p):
    return dt.datetime.fromtimestamp(Path(p).stat().st_mtime)


def git_blob(rev, rel):
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "%s:%s" % (rev, rel)], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def git_hash(p):
    return subprocess.run(["git", "-C", str(ROOT), "hash-object", str(p)], capture_output=True, text=True).stdout.strip()


# 1. CHECKPOINT: версия до запуска — последняя закоммиченная до 18.11 (d137ab4d = 59dd4784 = 239fdcab, проверено cmp)
old = json.loads((X / "ckpt_59dd.json").read_text(encoding="utf-8"))
new = json.loads((ROOT / "docs/otchety/harj_x1/CHECKPOINT.json").read_text(encoding="utf-8"))
added = sorted(set(new) - set(old))
removed = sorted(set(old) - set(new))
changed = sorted(k for k in set(old) & set(new) if old[k] != new[k])
print("CHECKPOINT: ключей до %d, после %d; добавлены %s; удалены %s; изменены %s" % (len(old), len(new), added, removed, changed))
print("CHECKPOINT mtime %s" % mt(ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"))
for k in added:
    v = new[k]
    t = v.get("registered_at") or v.get("written_at") or v.get("time_local") or "" if isinstance(v, dict) else ""
    print("  %s: время в ключе %s" % (k, t))

# 2. ALL_TRIALS: прежние строки — префикс новых?
o = (X / "trials_239f.csv").read_text(encoding="utf-8").splitlines()
n = (ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv").read_text(encoding="utf-8").splitlines()
print("ALL_TRIALS: строк до %d, после %d; прежние — префикс: %s" % (len(o), len(n), n[:len(o)] == o))
for line in n[len(o):]:
    print("  добавлена: %s" % line[:120])
print("ALL_TRIALS mtime %s" % mt(ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"))

# 3. данные снимка: S-RCK, K1, X1, W5-G
rck = ROOT / "data/regen/harj_struct/R/rck.parquet"
print("rck sha %s (= sha в ME ADMIT.json 10:35 и в шапке EVAL 11:13: %s); mtime %s" % (sha(rck)[:16], sha(rck).startswith("97d6fff21834f09e"), mt(rck)))
for p in (ROOT / "data/fwd/models/k1.parquet", ROOT / "data/fwd/models/new/k1.parquet", ROOT / "data/regen/harj_deep/E1/x1.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet"):
    print("%s: mtime %s, изменён после запуска: %s" % (p.relative_to(ROOT), mt(p), mt(p) > T0))

# 4. документы W12/AG (верхний уровень) и FIX (кроме ADMIT.*)
lock = json.loads((FIX / "ADMIT.lock").read_text(encoding="utf-8"))
for p in sorted(AGD.glob("*")):
    if p.is_file():
        rel = str(p.relative_to(ROOT))
        b = git_blob("59dd4784", rel)
        print("AG/%s: mtime %s; после запуска: %s; = blob 59dd4784: %s" % (p.name, mt(p), mt(p) > T0, b == git_hash(p) if b else "не в коммите"))
for p in sorted(FIX.glob("*")):
    if p.is_file() and not p.name.startswith("ADMIT"):
        print("FIX/%s: sha = замку: %s; mtime %s" % (p.name, lock["sha256"]["fix"].get(p.name) == sha(p), mt(p)))
print("выходы W12/AG существуют: %s" % (ROOT / "data/regen/harj_struct/W12/AG").exists())
