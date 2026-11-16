"""W6_DX (Ж-283, 5а): мутанты `w6dx.py`, `w6dx_dist.py`, `w6dx_out.py` из `W6_DX/GATES.md` и пакета — копии файла в tmp_path с подложенной правкой (дерево не правится); проверки `k_*` на честном коде проходят (`test_honest`).
Подмодули (`DI`, `IO`) подменяются у настоящего `w6dx` через monkeypatch (восстанавливается). Выходы мутантов — только tmp_path. Ловятся AssertionError / SystemExit (падение сборки с другой ошибкой — AssertionError «build упал»)."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

import test_s18_w6dx_real as RL
import test_s18_w6dx_ver as V
import test_s18_wr_ver as R
from models_v2.s18 import w6dx as WD

REL = {"self": "models_v2/s18/w6dx.py", "DI": "models_v2/s18/w6dx_dist.py", "IO": "models_v2/s18/w6dx_out.py"}


def attach(mp, tmp, target: str, edits: list):
    m = R.load_mut(REL[target], edits, tmp, "mut_" + target) if edits else WD
    if target == "self" or not edits:
        return m
    mp.setattr(WD, target, m)
    return WD


def built(m, ready=True):
    try:
        return m.build(ready)
    except SystemExit:
        raise
    except Exception as e:      # noqa: BLE001 — падение сборки мутанта = отказ, не счёт
        raise AssertionError("build упал: %s: %s" % (type(e).__name__, str(e)[:80])) from e


def k_table(m, mp, tmp):
    assert not V.cmp_table(built(m)["DX_TABLE"]), "DX_TABLE ≠ независимому пересчёту"


def k_day(m, mp, tmp):
    assert not V.cmp_day(built(m)["DX_DAY"]), "DX_DAY ≠ независимому пересчёту"


def k_dist(m, mp, tmp):
    assert not V.cmp_dist(built(m)["DX_DIST"]), "DX_DIST ≠ независимому пересчёту"


def k_years(m, mp, tmp):
    assert not V.cmp_years(built(m)["DX_YEARS"]), "DX_YEARS ≠ независимому пересчёту"


def k_years_identity(m, mp, tmp):
    """Вклад периода строки без эталона (Q2L) испорчен: тождество Σ вкладов = Δ обязано отказать записи."""
    tp, ls, d = m.load(True)
    orig = m.AY.years

    def bad(tp_, ls_, comps):
        y = orig(tp_, ls_, comps=comps)
        i = y[(y["series"] == "W7-Q2L") & (y["base"] == "S-RCK") & (y["kind"] == "period")].index[0]
        y.loc[i, "contrib_pct"] += 0.01
        return y
    mp.setattr(m.AY, "years", bad)
    assert R.refused(m.years, tp, ls, True), "испорченный вклад периода не отклонён"


def k_not_ready(m, mp, tmp):
    out = built(m, False)
    assert len(out["DX_TABLE"]) == 12 and not any("W7-Q2L" in set(df["series"]) | set(df["base"]) for df in out.values()), "строки Q2L построены без ряда/ключа"


def k_ready(m, mp, tmp):
    assert m.q2l_ready() is True
    with mp.context() as c:
        c.setattr(m, "Q2L", tmp / "net.parquet")
        assert m.q2l_ready() is False, "строки Q2L строятся без ряда"
    ck = tmp / "ck.json"
    ck.write_text('{"S.W6.Q.registered": {"n": 1026}}', encoding="utf-8")
    with mp.context() as c:
        c.setattr(m.REG, "CKPT", ck)
        assert m.q2l_ready() is False, "строки Q2L строятся без ключа S.W7.R.registered"


def sandbox(m, mp, tmp, files=()):
    out = tmp / "out"
    out.mkdir()
    for f in files:
        shutil.copy(f, out / f.name)
    mp.setattr(m, "OUT", out)
    mp.setattr(m, "REPORT", out / "REPORT.md")
    return out


def no_count(m, mp):
    mp.setattr(m, "build", lambda ready: (_ for _ in ()).throw(AssertionError("счёт начат до отказа")))


def k_write_needs_ready(m, mp, tmp):
    out = sandbox(m, mp, tmp)
    mp.setattr(m, "q2l_ready", lambda: False)
    no_count(m, mp)
    msg = R.refused(m.main, ["--write"])
    assert msg and "запись отказана" in msg and not list(out.iterdir()), "`--write` без Q2L не отказан"


def k_write_once(m, mp, tmp):
    no_count(m, mp)
    for i, only in enumerate(("DX_DAY.csv", "REPORT.md", "DX_TABLE.csv")):
        out = tmp / ("o%d" % i)
        out.mkdir()
        shutil.copy(V.DXD / only, out / only)
        mp.setattr(m, "OUT", out)
        mp.setattr(m, "REPORT", out / "REPORT.md")
        before = R.snap(out)
        msg = R.refused(m.main, ["--write"])
        assert msg and "выходы уже есть" in msg and R.snap(out) == before, "повторная запись при существующем %s не отказана" % only


def k_io_write(m, mp, tmp):
    p = tmp / "f.csv"
    p.write_text("old", encoding="utf-8")
    assert R.refused(m.IO.write, p, "new") and p.read_text(encoding="utf-8") == "old", "IO.write перезаписал файл"
    q = tmp / "g.csv"
    m.IO.write(q, "new")
    assert q.read_text(encoding="utf-8") == "new" and sorted(x.name for x in tmp.iterdir()) == ["f.csv", "g.csv"], "остатки tmp-файла"


def k_io_cmp(m, mp, tmp):
    ref = tmp / "ref.csv"
    ref.write_text("series,base,a,b\nS,B,1.0,0.123456789012\n", encoding="utf-8")
    row = lambda a, b: pd.DataFrame([dict(series="S", base="B", a=a, b=b)])  # noqa: E731
    m.IO.cmp(row(1.0 + 1e-10, 0.123456789012), ref, ("series", "base"), (), ("a",), "t")
    for df, tol, ex in ((row(1.0 + 1e-8, 0.123456789012), ("a",), ()), (row(1.0, 0.123456789013), (), ("b",)), (row(1.0, 0.1234567891), (), ("b",))):
        assert R.refused(m.IO.cmp, df, ref, ("series", "base"), ex, tol, "t"), "расхождение сверки не замечено"
    assert not m.IO.same(1.0 + 1e-6, 1.0) and m.IO.same(0.1234567890123, 0.123456789012)


def k_write_roundtrip(m, mp, tmp):
    out = sandbox(m, mp, tmp)
    assert m.main(["--write"]) == 0
    for f in RL.FILES:
        assert m.IO.file_body(out / f.name) == m.IO.file_body(f), "%s: тело ≠ боевому" % f.name
    for f in RL.FILES[:4]:
        assert RL.CODE in RL.head(out / f.name) and RL.Q2L_IN in RL.head(out / f.name), "шапка %s: sha кода / входов" % f.name
    assert R.refused(m.main, ["--write"]) and m.main(["--check"]) == 0


def k_check(m, mp, tmp):
    out = sandbox(m, mp, tmp, RL.FILES)
    before = R.snap(out, m.REG.CKPT, m.REG.TRIALS, V.DXD)
    assert m.main(["--check"]) == 0 and R.snap(out, m.REG.CKPT, m.REG.TRIALS, V.DXD) == before, "`--check` на честных выходах: rc ≠ 0 или файлы изменены"
    for name, old, new in (("DX_DIST.csv", ",739,809,650,", ",738,809,650,"), ("REPORT.md", "0,0847", "0,0848"), ("DX_TABLE.csv", "0.138989145823", "0.138989145824")):
        p = out / name
        txt = p.read_text(encoding="utf-8")
        assert old in txt
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        assert m.main(["--check"]) == 1, "подмена в %s не замечена" % name
        p.write_text(txt, encoding="utf-8")


HONEST = (k_table, k_day, k_dist, k_years, k_years_identity, k_not_ready, k_ready, k_write_needs_ready, k_write_once, k_io_write, k_io_cmp, k_write_roundtrip, k_check)
SELF, DIST, OUTM = "self", "DI", "IO"
MUT = {
    "x01_znak_delta_v_dne": (SELF, [("dfull = 100.0 * (float(ls[h].mean()) - qb) / qb", "dfull = 100.0 * (qb - float(ls[h].mean())) / qb")], [k_day]),
    "x02_den_plus_odin": (SELF, [("float(ls[h][i[0]]) - float(ls[b][i[0]])", "float(ls[h][i[0] + 1]) - float(ls[b][i[0] + 1])")], [k_day]),
    "x03_vklad_dnya_s_drugoj_bazoj": (SELF, [("qb, n = float(ls[b].mean()), len(tp)", "qb, n = float(ls[h].mean()), len(tp)")], [k_day]),
    "x04_Q2L_bez_klyucha": (SELF, [("return Q2L.exists() and isinstance(C.read_cp(REG.CKPT).get(K_REG), dict)", "return Q2L.exists()")], [k_ready]),
    "x05_Q2L_bez_ryada": (SELF, [("return Q2L.exists() and isinstance(C.read_cp(REG.CKPT).get(K_REG), dict)", "return isinstance(C.read_cp(REG.CKPT).get(K_REG), dict)")], [k_ready]),
    "x06_stroki_Q2L_bez_gotovnosti": (SELF, [("if ready else [])", ")")], [k_not_ready]),
    "x07_write_bez_Q2L": (SELF, [('if "--write" in argv and not ready:', "if False:")], [k_write_needs_ready]),
    "x08_write_pri_sushchestvuyushchikh": (SELF, [('if "--write" in argv and any(p.exists()', "if False and any(p.exists()")], [k_write_once]),
    "x09_write_all_vmesto_any": (SELF, [("any(p.exists() for p", "all(p.exists() for p")], [k_write_once]),
    "x10_check_pishet": (SELF, [('if "--check" in argv:\n', 'if "--check" in argv:\n        (OUT / "x.log").write_text("x")\n')], [k_check]),
    "x11_check_vsegda_0": (SELF, [("return 1 if bad else 0", "return 0")], [k_check]),
    "x12_check_bez_REPORT": (SELF, [('bad += [] if REPORT.exists() and IO.file_body(REPORT) == rep else ["REPORT"]', "bad += []")], [k_check]),
    "x13_check_ne_vse_tablitsy": (SELF, [("for t, df in out.items() if not", "for t, df in list(out.items())[:2] if not")], [k_check]),
    "x14_shapka_bez_vhodov_Q2L": (SELF, [("+ ([Q2L] if Q2L.exists() else [])", "+ []")], [k_write_roundtrip]),
    "x15_H_R1_perevernuta": (SELF, [('("W6-Q2", "W7-Q2L")', '("W7-Q2L", "W6-Q2")')], [k_table]),
    "x16_period_plus_odin": (SELF, [("m = mk[r.period]", "m = np.roll(mk[r.period], 1)")], [k_years]),
    "x17_tozhdestvo_vkladov_snyato": (SELF, [("if gap > 1e-10:", "if False:")], [k_years_identity]),
    "x18_nichya_kak_vyigrysh": (DIST, [("w, lo = dd < 0, dd > 0", "w, lo = dd <= 0, dd > 0")], [k_dist]),
    "x19_znak_raznosti_dist": (DIST, [("dd_all, lb = ls[h] - ls[b], ls[b]", "dd_all, lb = ls[b] - ls[h], ls[b]")], [k_dist]),
    "x20_aktivnye_stroge": (DIST, [(">= ACTIVE", "> ACTIVE")], [k_dist]),
    "x21_luchshie_dni_so_smesheniem": (DIST, [("s[:k].sum()", "s[1:k + 1].sum()")], [k_dist]),
    "x22_god_po_d_a_ne_t_plus": (DIST, [("y = pd.DatetimeIndex(tp).year.to_numpy()", "y = pd.DatetimeIndex(d).year.to_numpy()")], [k_dist]),
    "x23_IO_perezapis": (OUTM, [('if p.exists():\n        raise SystemExit("%s уже есть — повторная запись отказана" % p.name)', "if False:\n        pass")], [k_io_write]),
    "x24_IO_file_body_ne_propuskaet_shapku": (OUTM, [('skip = "<!--" if p.suffix == ".md" else "#"', 'skip = "<!--"')], [k_check]),
    "x25_IO_same_slabyj": (OUTM, [('return float("%.12g" % float(a)) == float(b)', "return abs(float(a) - float(b)) < 1e-6")], [k_io_cmp]),
    "x26_IO_dopusk_1e3": (OUTM, [("> 1e-9] +", "> 1e-3] +")], [k_io_cmp]),
}


@pytest.mark.parametrize("fn", HONEST, ids=lambda f: f.__name__)
def test_honest(fn, monkeypatch, tmp_path):
    fn(WD, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutant_caught(k, monkeypatch, tmp_path):
    target, edits, checks = MUT[k]
    m = attach(monkeypatch, tmp_path, target, edits)
    why = None
    for i, c in enumerate(checks):
        sub = tmp_path / ("c%d" % i)
        sub.mkdir()
        try:
            c(m, monkeypatch, sub)
        except (AssertionError, SystemExit) as e:
            why = "%s: %s" % (c.__name__, str(e)[:90])
            break
    print("ПОЙМАН", k, why)
    assert why, "мутант %s не пойман проверками %s" % (k, [c.__name__ for c in checks])
