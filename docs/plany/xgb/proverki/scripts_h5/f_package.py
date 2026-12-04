"""(е) Пакет заморозки: sha256 файлов рядов / сравнения / кода из ZAMOROZKA.json против диска; `reg` раньше `res` в REESTR.csv; расширенный code_sha; сухое наложение заготовок строк на FIX_R4_SPEC.csv
(свой разбор csv, семантика `patch` / `new` по `common/fix_h_s12.apply_overlay`); числа версии; запуск `h5_main --check`, `lest_xg5.run --check`, тестов автора с контролем «не пишет» (sha каталогов до / после).
Пишет VH5_E_PACKAGE.csv."""
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vh5lib as V  # noqa: E402

ROOT = V.ROOT
OUT = []


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rec(item, ok, detail=""):
    OUT.append({"item": item, "ok": bool(ok), "detail": str(detail)})
    print(("OK   " if ok else "FAIL ") + item + (": " + str(detail) if detail else ""))


def dir_sha(paths) -> str:
    h = hashlib.sha256()
    for base in paths:
        base = Path(base)
        for p in sorted(base.rglob("*") if base.is_dir() else [base]):
            if p.is_file() or p.is_symlink():
                h.update(str(p.relative_to(ROOT)).encode() + (sha(p).encode() if p.exists() else b"-"))
    return h.hexdigest()


def sha_files(z):
    bad = [r["path"] for k in ("series", "comparators") for r in z[k] if (ROOT / r["path"]).exists() and sha(ROOT / r["path"]) != r["sha256"]]
    miss = [r["path"] for k in ("series", "comparators") for r in z[k] if not (ROOT / r["path"]).exists()]
    rec("sha256 12 файлов рядов XL6 (parquet + json) = диск", len(z["series"]) == 12 and not [r for r in z["series"] if sha(ROOT / r["path"]) != r["sha256"]], f"{len(z['series'])} файлов")
    rec("sha256 22 файлов сравнения (I5, K2, D1, панель) = диск", len(z["comparators"]) == 22 and not bad and not miss, f"расхождений {len(bad)}, отсутствует {len(miss)}")
    rec("sha256 21 файла кода = диск (на момент проверки)", all(sha(ROOT / r["file"]) == r["sha256"] for r in z["code_files"]), f"{len(z['code_files'])} файлов")
    md = (ROOT / "docs/plany/xgb/h5/ZAMOROZKA.md").read_text(encoding="utf-8")
    shas = set(re.findall(r"`([0-9a-f]{64})`", md))
    js = {r["sha256"] for k in ("series", "comparators", "code_files") for r in z[k]} | {z["code_sha_old"], z["code_sha_ext"]}
    rec("sha в ZAMOROZKA.md ⊂ ZAMOROZKA.json и наоборот", shas == js, f"md {len(shas)}, json {len(js)}")
    return z


def registry():
    rows = list(csv.DictReader((ROOT / "docs/otchety/gl3v/REESTR.csv").open(encoding="utf-8")))
    for v in ("К0", "К1"):
        ident = f"LAD.XG5.XL6.{v}"
        assert "К" in ident
        reg = [(i, r) for i, r in enumerate(rows) if r["id"] == ident and r["kind"] == "reg" and r["h"] == "5"]
        res = [(i, r) for i, r in enumerate(rows) if r["id"] == ident and r["kind"] == "res" and r["h"] == "5"]
        ok = len(reg) == 1 and len(res) == 1 and reg[0][0] < res[0][0] and reg[0][1]["time"] < res[0][1]["time"]
        meta = json.loads((V.R / "LEST/XG5/LEST.XG5.XL6_dev_s42.json").read_text())
        rec(f"реестр {ident}: reg раньше res (позиция и время), по одной строке", ok,
            f"reg {reg[0][0] if reg else None} {reg[0][1]['time'] if reg else ''} / res {res[0][0] if res else None} {res[0][1]['time'] if res else ''}; sha кода reg=res {reg[0][1]['code_sha'] == res[0][1]['code_sha']}; =ряд {reg[0][1]['code_sha'] == meta['code_sha']}")
    n_lad = sum(1 for r in rows if r["id"].startswith("LAD.XG5.XL6"))
    rec("в реестре нет лишних строк LAD.XG5.XL6.*", n_lad == 4, f"строк {n_lad}")


def code_sha(z):
    spec = (ROOT / "models_v2/gl3v/lest_xg5/spec.py").read_text(encoding="utf-8")
    code_files = re.search(r"CODE_FILES = \((.*?)\)", spec).group(1)
    code_files = [x.strip().strip('"') for x in code_files.split(",") if x.strip()]
    ext = re.search(r"EXT = \((.*?)\)\n", spec, re.S).group(1)
    ext = [x.strip().strip('"') for x in re.split(r",\s*", ext.replace("\n", " ")) if x.strip().strip('"')]

    def calc(names_local, names_g):
        h = hashlib.sha256()
        for n in names_local:
            h.update(f"{n}:".encode() + (ROOT / "models_v2/gl3v/lest_xg5" / n).read_bytes())
        for n in names_g:
            h.update(f"{n}:".encode() + (ROOT / "models_v2/gl3v" / n).read_bytes())
        return h.hexdigest()
    old, ext_full = calc(code_files, ext), calc(code_files + ["run.py", "report.py"], ext)
    man = json.loads((ROOT / "docs/plany/lestnicy/XG5/rezultat/MANIFEST.json").read_text())["code_sha"]
    meta = json.loads((V.R / "LEST/XG5/LEST.XG5.XL6_dev_s42.json").read_text())["code_sha"]
    rec("прежний code_sha воспроизведён (= MANIFEST.json = мета рядов)", old == z["code_sha_old"] == man == meta, old[:12])
    rec("расширенный code_sha воспроизведён (4 файла + run.py + report.py, затем EXT)", ext_full == z["code_sha_ext"], ext_full[:12])
    rec("расширенный ≠ прежнего (run.py и report.py реально вошли)", ext_full != old)
    covered = {f"models_v2/gl3v/lest_xg5/{n}" for n in code_files + ["run.py", "report.py"]} | {f"models_v2/gl3v/{n}" for n in ext}
    # модули, которые реально исполняются при обучении XL6 (прочитаны вручную: series.compute → t2s5.calc.{series,fit_anchor,hp_of,make_ctx} → t2.steps.{fit_es,predict}, t2.ctx.Ctx → t2.core.x0_order, t2.spec.H0, common.data)
    train_path = ["lest_xg5/series.py", "lest_xg5/spec.py", "t2s5/calc.py", "t2/steps.py", "t2/ctx.py", "t2/core.py", "t2/spec.py", "common/data.py"]
    miss = [m for m in train_path if f"models_v2/gl3v/{m}" not in covered]
    xo = V.R / "T2/x0_order.parquet"
    zj = json.dumps(z)
    rec("расширенный code_sha покрывает модули пути обучения XL6 (ручной список из 8 модулей)", not miss, "вне sha: " + ", ".join(miss) + " (t2/spec.py: H0 — шаг, subsample, colsample, mcw, alpha, lambda, gamma)")
    rec("вход порядка строк `T2/x0_order.parquet` (влияет на subsample: M17 full до ±0,0004) есть в списках sha пакета", sha(xo) in zj, f"sha256 {sha(xo)[:12]}…; в ZAMOROZKA.json {'есть' if sha(xo) in zj else 'нет'}; косвенно покрыт `inputs_key` рядов")


def overlay(z):
    md = (ROOT / "docs/plany/xgb/h5/ZAMOROZKA.md").read_text(encoding="utf-8")
    block = re.search(r"\*\*Наложение.*?```\n(.*?)```", md, re.S).group(1)
    rows_md = list(csv.reader(io.StringIO(block)))
    cols = ["h", "team", "model", "role", "series_id", "kl", "rec", "source", "decision"]
    md_rows = [dict(zip(cols, r)) for r in rows_md if r]
    rec("заготовка FIX_R<N>_SPEC.csv: 2 строки по 9 полей (md)", len(md_rows) == 2 and all(len(r) == 9 for r in rows_md), f"{len(md_rows)} строк")
    rec("заготовка md = ZAMOROZKA.json fix_spec_rows", md_rows == [{k: str(v) for k, v in r.items()} for r in z["fix_spec_rows"]])
    spec = list(csv.DictReader((ROOT / "docs/otchety/gl3v/FIX/FIX_R4_SPEC.csv").open(encoding="utf-8")))
    key = lambda r: (r["h"], r["team"], r["series_id"], r["kl"])  # noqa: E731
    out = [dict(r) for r in spec]
    errs = []
    for a in md_rows:
        hit = [r for r in out if key(r) == key(a)]
        if a["source"] == "patch":
            if len(hit) != 1:
                errs.append(f"patch: найдено {len(hit)}")
            else:
                hit[0].update(role=a["role"], rec=a["rec"])
        elif hit:
            errs.append("new: строка уже есть")
        else:
            out.append(a)
    h5x = [r for r in out if r["h"] == "5" and r["model"] == "XGBoost"]
    simple_rec = [r["series_id"] for r in h5x if r["role"] == "simple" and r["rec"] == "да"]
    exact = [r["series_id"] for r in h5x if r["role"] == "exact"]
    rec("сухое наложение: patch попал ровно в 1 строку (I5), new — новой строкой", not errs, errs or "")
    rec("после наложения у XGBoost h5: ровно одна simple+рекомендованная = LAD.XG5.XL6.К1, точная = T2S2.D1", simple_rec == ["LAD.XG5.XL6.К1"] and exact == ["T2S2.D1"], f"simple/rec {simple_rec}, exact {exact}")
    vs = re.search(r"```\n(LAD\.XG5\.XL6\.К1,<.*?)\n```", md, re.S)
    rec("заготовка VERIFY_STATUS_ITOG: 5 полей (объект, вердикт, sha256, время, примечание)", bool(vs) and len(next(csv.reader([vs.group(1)]))) == 5)
    rec("имя файла в заготовке — `VERIFY_h5.md`, файл проверки назван `VERIFY_H5.md` (регистр различается; файловая система Mac его не различает, Linux — да)", "VERIFY_H5.md" in md, "мелкое замечание: имя в заготовке `VERIFY_h5.md`")


def numbers(z):
    A = pd.read_csv(V.OUTDIR / "VH5_A_WINDOWS.csv").set_index(["series", "window"])
    nm = dict(z["numbers"])
    mine = {"m17_dev": A.loc[("XL6K1", "dev"), "m17_mine"], "m17_full": A.loc[("XL6K1", "full"), "m17_mine"], "d1_dev": A.loc[("XL6K1", "dev"), "d1_mine"], "d1_full": A.loc[("XL6K1", "full"), "d1_mine"],
            "m17_dev_raw": A.loc[("XL6K0", "dev"), "m17_mine"], "m17_full_raw": A.loc[("XL6K0", "full"), "m17_mine"], "d1_dev_raw": A.loc[("XL6K0", "dev"), "d1_mine"], "d1_full_raw": A.loc[("XL6K0", "full"), "d1_mine"],
            "m17_full_strict": A.loc[("XL6K1", "full_strict"), "m17_mine"]}
    d = {k: abs(nm[k] - v) for k, v in mine.items()}
    rec("числа версии из заготовки (9 полей) = мой пересчёт из рядов", all(x < 1e-12 for x in d.values()) and set(d) == set(nm), f"max|Δ| = {max(d.values()):.2e}")


def run(cmd, watch):
    before = dir_sha(watch)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
    return r, before == dir_sha(watch)


def commands():
    reg = ROOT / "docs/otchety/gl3v/REESTR.csv"
    r, same = run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.xgbfix.h5_main", "--check"], [ROOT / "docs/plany/xgb/h5", reg, ROOT / "docs/plany/lestnicy/XG5", V.R / "LEST/XG5"])
    rec("`h5_main --check`: rc 0, «check: ok», каталоги h5, lestnicy/XG5, ряды LEST/XG5 и REESTR.csv не изменились", r.returncode == 0 and "check: ok" in r.stdout and same, r.stdout.strip()[-80:] + f"; не пишет: {same}")
    r, same = run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.lest_xg5.run", "--check"], [ROOT / "docs/plany/lestnicy/XG5", reg, V.R / "LEST/XG5", ROOT / "docs/plany/xgb/h5"])
    rec("`lest_xg5.run --check`: rc 0, ok, не пишет", r.returncode == 0 and "ok" in (r.stdout + r.stderr).lower() and same, (r.stdout + r.stderr).strip()[-120:] + f"; не пишет: {same}")
    r, same = run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_gl3v_xgbfix_h5_calc.py", "tests/test_gl3v_xgbfix_h5_doc.py", "--no-header"], [ROOT / "docs/plany/xgb/h5", reg])
    rec("тесты автора h5_calc + h5_doc зелёные, пакет и реестр не изменились", r.returncode == 0 and same, r.stdout.strip().splitlines()[-1])
    r, same = run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.xgbfix.h5_main", "--g4"], [ROOT / "docs/plany/xgb/h5"])
    rec("`h5_main --g4` (sha рядов и code_sha)", r.returncode == 0, r.stdout.strip()[-120:])


def main():
    z = json.loads((ROOT / "docs/plany/xgb/h5/ZAMOROZKA.json").read_text(encoding="utf-8"))
    sha_files(z)
    registry()
    code_sha(z)
    overlay(z)
    numbers(z)
    commands()
    V.save_csv(pd.DataFrame(OUT), "VH5_E_PACKAGE.csv")


if __name__ == "__main__":
    main()
