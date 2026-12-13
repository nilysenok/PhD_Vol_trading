"""AL-TUNE-T, тестировщик: запись `al_tune.write` (таблица `S_AL_TUNE.csv`, ключ `S.AL.TUNE` слиянием) и проверки `al_tune_chk` — AL-M9 («`--check` пишет»), N.G1–N.G3
(S_AL_SPEC разд. 5.5, 8; GATES_AL N.G1–N.G3). Всё в tmp: `al_tune.CSV`, `r_reg.CKPT`, `al_tune_chk.CKPT/WATCH` подменены на копии, обучение `al_tune.run` — построенные таблицы повторов.
Ответ ключа сверяется с независимым пересчётом из тех же чисел; формат файла — indent 1 + sort_keys, чужие ключи сохранены. `--check` проверяется независимым sha256 до и после (не только своим); мутанты — копии модуля.
Боевые файлы (`docs/`, `data/`, реестр, CHECKPOINT) не пишутся (класс № 145): перед запуском мутанта проверяется, что пути — tmp."""
import hashlib
import json

import pytest

import test_s18_al_h as H
import test_s18_al_tune_h as TH
import test_s18_al_tune_rules as TR


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    TH.reset()


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fake_run(F, bad=()):
    def run(tasks):
        return [dict(scen=s, r=r, f=dict(F[(s, r)]), bad=list(bad) if (s, r) == ("mem", 0) else [], wall=0.0) for s, r in tasks], 1.5
    return run


@pytest.fixture()
def out(tmp_path, monkeypatch):
    from models_v2.s18 import r_reg
    T, chk = TH.T(), H.real("tune_chk")
    real_ck = r_reg.CKPT
    ck, csv = tmp_path / "CHECKPOINT.json", tmp_path / "S_AL_TUNE.csv"
    ck.write_bytes(real_ck.read_bytes())
    monkeypatch.setattr(r_reg, "CKPT", ck)
    monkeypatch.setattr(T, "CSV", csv)
    monkeypatch.setattr(chk, "CKPT", ck)
    monkeypatch.setattr(chk, "WATCH", [csv, ck, real_ck.parent / "ALL_TRIALS.csv"])
    F, new, _, d = TR.build(0.2, 0.1, 0.1, 0.2)
    monkeypatch.setattr(T, "run", fake_run(F))
    return dict(T=T, chk=chk, ck=ck, csv=csv, real=real_ck, F=F, d=d, new=new, monkeypatch=monkeypatch)


def test_write_merges_key_in_indent1_sorted_format_and_keeps_other_keys(out):
    before_real = sha(out["real"])
    base = {k: v for k, v in json.loads(out["ck"].read_text(encoding="utf-8")).items() if k != "S.AL.TUNE"}   # боевой ключ мог уже быть записан: он заменяется, остальное сохраняется
    key = out["T"].write()
    assert sha(out["real"]) == before_real                           # боевой CHECKPOINT не тронут
    txt = out["ck"].read_text(encoding="utf-8")
    cp = json.loads(txt)
    assert txt == json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)
    assert cp["S.AL.TUNE"] == key and {k: v for k, v in cp.items() if k != "S.AL.TUNE"} == base and len(base) > 5
    assert not out["ck"].with_suffix(".json.tmp").exists()


def test_key_numbers_equal_independent_recomputation(out):
    key, d = out["T"].write(), out["d"]
    db, sd = d.mean(), d.std(ddof=1)
    assert all(key["n2"][k] == pytest.approx(v) for k, v in dict(d_bar=db, sd=sd, lo=db - 1.753 * sd / 4.0, hi=db + 1.753 * sd / 4.0).items())
    sd_hat = max(out["new"]["mem"].std(ddof=1), out["new"]["int"].std(ddof=1))
    assert key["sd_hat"] == pytest.approx(sd_hat) and (key["R"], key["flag_high_spread"]) == (TR.ref_R(sd_hat)[0], False)
    assert key["n2"]["passed"] is True and key["n1_ok"] is True and key["seeds"] == [20261114, 270, 1] and key["reps"] == 16
    assert (key["n1_months"], key["n1_ties"], key["n1_changed"]) == (480, 96, 48)
    assert key["csv_sha256"] == sha(out["csv"]) and key["spec_sha256"] == hashlib.sha256(TH.H.ROOT.joinpath("docs/otchety/harj_struct/S_AL_SPEC.md").read_bytes()).hexdigest()


def test_csv_schema_and_values_roundtrip(out):
    import pandas as pd
    out["T"].write()
    raw = out["csv"].read_bytes()
    assert raw.startswith(b"key,value,status\n") and b"\r" not in raw
    df = pd.read_csv(out["csv"], dtype=str)
    assert list(df.columns) == ["key", "value", "status"] and df["key"].is_unique
    rows = {k: float(v) for k, v in zip(df["key"], df["value"])}
    assert rows["N3.R"] == 32 and rows["S.mem.r15.e.AMT.new"] == out["F"][("mem", 15)]["e.AMT.new"]
    assert sum(k.startswith("S.") for k in rows) == 3 * 16 * len(out["F"][("mem", 0)])      # все повторы и все числа повтора записаны


def test_n1_problem_stops_write_and_nothing_is_written(out):
    out["monkeypatch"].setattr(out["T"], "run", fake_run(out["F"], bad=["mem AM r=0: Н.1 вне ничьих новая ≠ старой побитно"]))
    before = sha(out["ck"])
    with pytest.raises(SystemExit):
        out["T"].write()
    assert sha(out["ck"]) == before and not out["csv"].exists()      # ошибка кода (Н.1) — разбор до причины, таблица и ключ не пишутся


def test_write_refuses_foreign_checkpoint_format_and_leaves_it(out):
    cp = json.loads(out["ck"].read_text(encoding="utf-8"))
    out["ck"].write_text(json.dumps(cp, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    before = sha(out["ck"])
    with pytest.raises(SystemExit):
        out["T"].write()
    assert sha(out["ck"]) == before


def readonly_holds(mod, out, fn_name="check_rules"):
    assert str(mod.CKPT).startswith(str(out["ck"].parent)) and str(out["T"].CSV).startswith(str(out["ck"].parent))   # мутант не доберётся до боевых файлов
    out["monkeypatch"].setattr(mod, "CKPT", out["ck"])
    out["monkeypatch"].setattr(mod, "WATCH", [out["csv"], out["ck"], out["real"].parent / "ALL_TRIALS.csv"])
    before = (sha(out["csv"]), sha(out["ck"]), sha(out["real"].parent / "ALL_TRIALS.csv"))
    rc = mod.run(getattr(mod, fn_name), "--" + fn_name.replace("_", "-"))
    assert (sha(out["csv"]), sha(out["ck"]), sha(out["real"].parent / "ALL_TRIALS.csv")) == before     # свой sha, не sha самой проверки
    assert rc == 0


def test_check_rules_honest_on_written_outputs_and_readonly(out, capsys):
    out["T"].write()
    readonly_holds(out["chk"], out)
    assert "--check-rules: ok" in capsys.readouterr().out


def test_check_rules_fails_on_tampered_table(out):
    out["T"].write()
    out["csv"].write_text(out["csv"].read_text(encoding="utf-8").replace("N3.R,32.0", "N3.R,16.0"), encoding="utf-8")
    assert out["chk"].run(out["chk"].check_rules, "--check-rules") == 1
    assert out["T"].main(["--bogus"]) == 2


M9 = {"CSV": ('    bad, F = [], T.flat_of(rows)', '    T.CSV.write_text(T.CSV.read_text(encoding="utf-8") + "\\n", encoding="utf-8")\n    bad, F = [], T.flat_of(rows)', 1),
      "CHECKPOINT": ('    bad, F = [], T.flat_of(rows)', '    CKPT.write_text(CKPT.read_text(encoding="utf-8") + " ", encoding="utf-8")\n    bad, F = [], T.flat_of(rows)', 1)}


@pytest.mark.parametrize("target", list(M9))
def test_m9_check_that_writes_is_caught(out, tmp_path, target):
    out["T"].write()
    with H.mutant("tune_chk", [M9[target]], tmp_path / "m") if (tmp_path / "m").mkdir() is None else None as m:
        with pytest.raises(AssertionError):
            readonly_holds(m, out)


def test_m9_run_without_hash_comparison_is_caught(out, tmp_path):
    def writer():
        out["csv"].write_text("changed", encoding="utf-8")
        return []

    def holds(mod):
        out["monkeypatch"].setattr(mod, "WATCH", [out["csv"], out["ck"]])
        out["T"].write()
        assert mod.run(writer, "--x") == 1 and out["csv"].read_text() == "changed"   # проверка, изменившая выход, обязана сообщить об ошибке
    holds(out["chk"])
    (tmp_path / "m").mkdir()
    with H.mutant("tune_chk", [("ok = _hashes() == before", "ok = True", 1)], tmp_path / "m") as m:
        with pytest.raises(AssertionError):
            holds(m)


def test_check_iso_honest_and_m5_validation_seed_mutant_caught(out, tmp_path):
    assert out["chk"].check_iso() == []
    (tmp_path / "m").mkdir()
    with H.mutant("tune", [('AW.y_of(scen, "tune", r)', 'AW.y_of(scen, "valid", r)', 1)], tmp_path / "m", deps=("tune_chk",)):
        import sys
        assert sys.modules["models_v2.s18.al_tune_chk"].check_iso()      # проверка на мутанте обязана сообщить об ошибке
