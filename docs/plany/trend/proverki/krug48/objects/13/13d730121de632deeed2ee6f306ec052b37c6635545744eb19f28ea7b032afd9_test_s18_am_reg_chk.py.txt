"""S-AM-RUN, тестировщик: `am_run_chk` (`--check` / `--check-nest`, R.G2) и CLI `am_reg` (`--register` / `--check`). Проверки только читают (AM-M8, № 123): дерево tmp до и после побайтно то же;
вложение S-AMT ≡ S-RCK; контроль чувствительности (порча F на 1e-6 обязана ловиться); контроли am/amx/amp: до включения F = rck.F побитно, F > 0, даты. Мутации — копии `am_run_chk.py`. Всё через tmp."""
import pytest

import test_s18_am_reg_h as H
from models_v2.s18 import am_run_chk as CHK
from test_s18_am_reg_h import G, RUN, untouched  # noqa: F401


def _write(r, which=("AMT", "AM", "AMX", "AMP"), edit=None):
    r["d"].mkdir(exist_ok=True)
    for k in which:
        df = r["frames"][k].copy()
        if edit and k in edit:
            df = edit[k](df)
        df.to_parquet(r["d"] / ("%s.parquet" % k.lower()), index=False)


def _amt_f(df):
    df.loc[df["active"], "F"] *= 1 + 1e-6
    return df


def _inactive_f(df):
    df.loc[~df["active"], "F"] *= 1 + 1e-12
    return df


def _negative_f(df):
    df.loc[df["active"], "F"] = -1.0
    return df


def _scen(name, r, mp):
    mp.setattr(G, "TRIALS", r["t"])
    if name == "no_amt":
        return
    edit = {"amt_perturbed": dict(AMT=_amt_f), "am_inactive_f": dict(AM=_inactive_f), "am_negative_f": dict(AM=_negative_f)}.get(name)
    _write(r, edit=edit)
    if name == "blind_check":
        mp.setattr(RUN, "nest_bad", lambda df, rck: [])     # слепая сверка: порча F не ловится
    elif name == "rel_1e6":
        mp.setattr(RUN, "REL", 1e-6)     # допуск грубее 1e-8: сама проверка обязана заметить
    elif name == "rck_rewritten":
        df = r["rck"].copy()
        df.loc[3, "rv"] += 1.0
        df.to_parquet(r["p"], index=False)
    elif name == "registry_red":
        r["t"].write_text("\n".join(ln for ln in r["t"].read_text(encoding="utf-8").splitlines() if not ln.startswith("S-AMX")) + "\n", encoding="utf-8")


WANT = {"honest": 0, "no_amt": 1, "amt_perturbed": 1, "blind_check": 1, "rel_1e6": 1, "am_inactive_f": 1, "am_negative_f": 1, "rck_rewritten": 1, "registry_red": 1, "writes": 1}


def chk_problems(mod, tp, mp, name):
    r = H.rig(tp, mp)
    _scen(name, r, mp)
    if name == "writes":
        mp.setattr(mod, "check", lambda: (r["t"].write_text(r["t"].read_text(encoding="utf-8") + "\n", encoding="utf-8"), [])[1])     # писатель в реестр (хэшируется)
    before = H.snap(tp)
    rc = mod.main("--check-nest")
    bad = ["код %s вместо %s" % (rc, WANT[name])] * (rc != WANT[name])
    return bad + ["проверка изменила файлы"] * (name != "writes" and H.snap(tp) != before)


@pytest.mark.parametrize("name", sorted(WANT))
def test_check_nest_honest_module(tmp_path, monkeypatch, name):
    assert chk_problems(CHK, tmp_path, monkeypatch, name) == []


def test_check_nest_ok_prints_nest_summary(tmp_path, monkeypatch, capsys):
    r = H.rig(tmp_path, monkeypatch)
    _scen("honest", r, monkeypatch)
    assert CHK.main("--check") == 0
    out = capsys.readouterr().out
    assert "S-AMT против rck: строк 24; месяцев переоценки 2; расхождений 0" in out and "check-nest ok" in out


MUT = {
    "blind_check": [("for rel in (1e-7, 1e-6):", "for rel in ():")],
    "rel_1e6": [("for rel in (1e-7, 1e-6):", "for rel in ():")],
    "writes": [("if _hashes() != before:", "if False:")],
    "am_negative_f": [('elif not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):', "elif False:")],
    "am_inactive_f": [('if len(df) != len(rck) or df["F"].to_numpy()[off].tobytes() != rck["F"].to_numpy()[off].tobytes():', "if len(df) != len(rck):")],
    "no_amt": [('        return bad + ["нет %s — вложение S-AMT ≡ S-RCK не проверить" % p]', "        return bad")],
    "registry_red": [('bad += ["am_reg: " + b for b in REG.check()]', "bad += []")],
    "amt_perturbed": [("bad += [\"amt: \" + b for b in nb]", "bad += []")],
}


@pytest.mark.parametrize("name", sorted(MUT))
def test_mut_check_nest_is_caught(tmp_path, monkeypatch, name):
    m = H.mutant(CHK, tmp_path / "m", *MUT[name])
    assert chk_problems(m, tmp_path / "bad", monkeypatch, name) != []


def test_cli_register_then_check_is_read_only_and_repeat_refused(tmp_path):
    t, c, s, d = H.setup(tmp_path, syn=H.SYN_OLD)
    red = H.cli(["--check"], t, c, d)
    assert red.returncode == 1 and "FAIL" in red.stdout
    reg = H.cli(["--register"], t, c, d)
    assert reg.returncode == 0 and "n_base = 873, n_wide_base = 3451; N = 877, N_wide = 3459" in reg.stdout and "добавлено строк 4" in reg.stdout
    before = H.snap(tmp_path)
    ok = H.cli(["--check"], t, c, d)
    assert ok.returncode == 0 and "check ok: строк 4" in ok.stdout and "N 877 / N_wide 3459" in ok.stdout and H.snap(tmp_path) == before
    again = H.cli(["--register"], t, c, d)
    assert again.returncode != 0 and "уже зарегистрированы" in again.stderr and H.snap(tmp_path) == before
    assert H.cli([], t, c, d).returncode == 2


def test_cli_refuses_registration_without_syn_and_writes_nothing(tmp_path):
    t, c, s, d = H.setup(tmp_path, syn=None)
    before = H.snap(tmp_path)
    p = H.cli(["--register"], t, c, d)
    assert p.returncode != 0 and G.SYN in p.stderr and H.snap(tmp_path) == before


def test_cli_check_fails_when_output_older_than_registration(tmp_path):     # реестр позже прогноза: parquet с mtime до регистрации (№ 30)
    import os
    t, c, s, d = H.setup(tmp_path, syn=H.SYN_OLD)
    assert H.cli(["--register"], t, c, d).returncode == 0
    d.mkdir()
    (d / "amt.parquet").write_bytes(b"x")
    os.utime(d / "amt.parquet", (946684800, 946684800))     # 2000-01-01
    out = H.cli(["--check"], t, c, d)
    assert out.returncode == 1 and "не раньше mtime" in out.stdout
