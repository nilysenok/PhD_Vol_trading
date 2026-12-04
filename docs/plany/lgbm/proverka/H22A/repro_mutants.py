"""G7: мутанты в КОПИИ модуля (scratch вне репозитория). Для каждого: (1) тесты автора на копии, (2) числа боевого пути report.build на dev."""
import shutil, subprocess, sys, json
from pathlib import Path

REPO = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm")
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22a/mut")
DR = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v"
PKG = "models_v2/gl3v/lgbm_h22a/"

MUT = {
    "base": [],
    "M1_d_le_D": [("stages.py", 'D["tp"].to_numpy("datetime64[ns]")', 'D["date"].to_numpy("datetime64[ns]")')],
    "M2a_anchor_am_d+1": [("anchors.py", 'P["am"] = g["rv"].transform(lambda s: s.rolling(win_m, min_periods=minobs).mean())',
                           'P["am"] = g["rv"].transform(lambda s: s.rolling(win_m, min_periods=minobs).mean().shift(-1))')],
    "M2b_anchor_ag_d+1": [("anchors.py", 'transform(lambda s: s.rolling(win_g, min_periods=minobs).mean()))',
                           'transform(lambda s: s.rolling(win_g, min_periods=minobs).mean().shift(-1)))')],
    "M3_tie_larger": [("layers.py", "np.array(grid, float)[np.argmin(C, axis=1)]", "np.array(grid, float)[len(grid) - 1 - np.argmin(C[:, ::-1], axis=1)]")],
    "M4_floor_arith_mean": [("anchors.py", 'P["ag"] = np.exp(P.groupby("ticker", sort=False)["_lr"].transform(lambda s: s.rolling(win_g, min_periods=minobs).mean()))',
                             'P["ag"] = P.groupby("ticker", sort=False)["rv"].transform(lambda s: s.rolling(win_g, min_periods=minobs).mean())')],
    "M5_no_centering": [("layers.py", "lo = lf + w * ((la - ma) - (lf - mk))", "lo = lf + w * ((la) - (lf - mk))")],
    "M6_neighbor_shift0": [("stages.py", "SHIFT = 1 ", "SHIFT = 0 ")],
    "M7_H21": [("anchors.py", "H = 22", "H = 21")],
    "M8_MINP_1": [("layers.py", "MINP = 60 ", "MINP = 1 ")],
    "M9_MINB_1": [("layers.py", "MINB = 12 ", "MINB = 1 ")],
    "M10_pairs_closed_with_lt": [("layers.py", 'side="right"', 'side="left"')],
}

SNIP = """
import sys, warnings; warnings.filterwarnings('ignore')
from models_v2.gl3v.lgbm_h22a import report
R = report.build(%r)
t = R['stages'].set_index('id')
for i in ('S1','S2','S3'):
    r = t.loc[i]; print('NUM', i, round(float(r['эффект_%%']),4), int(r['лет_лучше']), int(r['бумаг_лучше']), round(float(r['p_DM']),5))
""" % DR


def build(name, edits):
    d = SCR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copytree(REPO / "models_v2", d / "models_v2", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (d / "tests").mkdir()
    for p in REPO.glob("tests/test_gl3v_lgbm_h22a*.py"):
        shutil.copy(p, d / "tests" / p.name)
    for rel in ("docs/plany/lgbm/gipotezy_h22", "docs/plany/lgbm/gipotezy_h1"):
        if (REPO / rel).exists():
            shutil.copytree(REPO / rel, d / rel)
    shutil.copy(REPO / "docs/plany/lgbm/REESTR_LGBM.csv", d / "docs/plany/lgbm/REESTR_LGBM.csv")
    for f, old, new in edits:
        p = d / PKG / f
        s = p.read_text()
        assert s.count(old) == 1, (name, f, old, s.count(old))
        p.write_text(s.replace(old, new))
    return d


def run(name, edits):
    d = build(name, edits)
    env = {"PYTHONPATH": str(d), "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": "/Users/nilysenok"}
    t = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "tests", "-q", "-p", "no:warnings", "-p", "no:cacheprovider", "-x" if False else "-q"],
                       cwd=d, env=env, capture_output=True, text=True)
    failed = [l for l in t.stdout.splitlines() if l.startswith("FAILED")]
    tail = t.stdout.strip().splitlines()[-1] if t.stdout.strip() else t.stderr[-300:]
    n = subprocess.run([sys.executable, "-c", SNIP], cwd=d, env=env, capture_output=True, text=True)
    nums = [l for l in n.stdout.splitlines() if l.startswith("NUM")] or [n.stderr[-300:]]
    return dict(name=name, tests=tail, failed=failed, nums=nums)


if __name__ == "__main__":
    only = sys.argv[1:] or list(MUT)
    for k in only:
        r = run(k, MUT[k])
        print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
