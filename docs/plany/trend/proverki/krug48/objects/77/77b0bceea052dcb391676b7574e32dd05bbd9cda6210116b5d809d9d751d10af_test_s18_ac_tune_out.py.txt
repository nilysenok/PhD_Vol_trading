"""AC-TUNE-T, тестировщик: запись `ac_tune.write` (таблица `S_AC_TUNE.csv`, ключ `S.AC.TUNE` слиянием), отказы до записи и проверки `ac_tune_chk` — AC-M12 («`--check` пишет»), N.G1 (S_AC_SPEC разд. 5.7).
Всё в tmp: `ac_tune.CSV`, `r_reg.CKPT`, `ac_tune_chk.CKPT/WATCH/AC_DIR` подменены на копии, счёт `ac_tune.run` — построенные таблицы повторов (боевой счёт не запускается).
Ключ сверяется с независимым пересчётом (numpy); формат файла — indent 1 + sort_keys, чужие ключи сохранены. Боевые файлы не пишутся (класс № 145): `sha` боевых до и после."""
import hashlib
import json

import pytest

import s18_ac_syn_helpers as H
import test_s18_ac_tune_rules as TR


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def fake_run(F, bad=(), calls=None, mutate=None):
    def run(tasks):
        if calls is not None:
            calls.append(1)
        if mutate:
            mutate()
        return [dict(scen=s, r=r, f=dict(F[(s, r)]), bad=list(bad) if (s, r) == ("mem", 0) else [], bad_calls=0, leaked=0, wall=0.0) for s, r in tasks], 1.5
    return run


@pytest.fixture()
def out(tmp_path, monkeypatch):
    from models_v2.s18 import r_reg
    T, chk = H.tune(), H.tune_chk()
    before = (H.sha(H.CKPT), H.sha(H.CSV_TUNE), H.sha(H.TRIALS))
    ck, csv = H.copy_ckpt(tmp_path), tmp_path / "S_AC_TUNE.csv"
    monkeypatch.setattr(r_reg, "CKPT", ck)
    monkeypatch.setattr(T, "CSV", csv)
    ac = tmp_path / "AC"
    ac.mkdir()
    monkeypatch.setattr(chk, "CKPT", ck)
    monkeypatch.setattr(chk, "WATCH", [csv, ck, H.TRIALS])
    monkeypatch.setattr(chk, "AC_DIR", ac)
    cp = json.loads(ck.read_text(encoding="utf-8"))
    for later in ("S.AC.TUNE", "S.AC.FREEZE", "S.AC.SYN", "S.AC.registered", "S.AC.eval"):      # чистая копия «до допуска»: ключей этого и следующих этапов нет (№ 178)
        cp.pop(later, None)
    ck.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    F, main = TR.build(0.2, 0.1)
    monkeypatch.setattr(T, "run", fake_run(F))
    yield dict(T=T, chk=chk, ck=ck, csv=csv, ac=ac, F=F, main=main, mp=monkeypatch, base=cp)
    assert (H.sha(H.CKPT), H.sha(H.CSV_TUNE), H.sha(H.TRIALS)) == before          # боевые файлы не тронуты


def test_write_merges_key_in_indent1_sorted_format_and_keeps_other_keys(out):
    key = out["T"].write()
    txt = out["ck"].read_text(encoding="utf-8")
    cp = json.loads(txt)
    assert txt == json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)
    assert cp["S.AC.TUNE"] == key and {k: v for k, v in cp.items() if k != "S.AC.TUNE"} == out["base"] and len(out["base"]) > 5
    assert not out["ck"].with_suffix(".json.tmp").exists()


def test_key_numbers_equal_independent_recomputation_and_hashes(out):
    key, main = out["T"].write(), out["main"]
    gf = json.loads(out["ck"].read_text(encoding="utf-8"))["S.AC.OR"]["g_full"]      # доли построены на H.GD, ключ делит на настоящий ḡ_full из S.AC.OR
    sd_hat = max(main[s].std(ddof=1) * H.GD[(s, "B")] / gf[s] for s in ("mem", "int"))
    assert key["sd_hat"] == pytest.approx(sd_hat) and (key["R"], key["flag_high_spread"]) == (TR.ref_R(sd_hat)[0], False) == (32, False)
    assert key["n1_ok"] is True and key["seeds"] == [20261114, 271, 1] and key["reps"] == 16 and key["rule"] == dict(z=1.645, thr=0.075, grid=[16, 32, 64, 96], ddof=1)
    assert (key["n1_months"], key["n1_ties"], key["n1_changed"]) == (480, 96, 48)
    assert key["csv_sha256"] == H.sha(out["csv"]) and key["spec_sha256"] == hashlib.sha256((H.ROOT / "docs/otchety/harj_struct/S_AC_SPEC.md").read_bytes()).hexdigest()
    cp = json.loads(out["ck"].read_text(encoding="utf-8"))
    assert key["g_full"] == {s: cp["S.AC.OR"]["g_full"][s] for s in ("mem", "int")} and key["g_A"] == {s: cp["S.AC.OR"]["g_A"][s] for s in ("mem", "int")}   # S-rob′ в Н.3 не входит


def test_csv_schema_and_values_roundtrip(out):
    import pandas as pd
    out["T"].write()
    raw = out["csv"].read_bytes()
    assert raw.startswith(b"key,value,status\n") and b"\r" not in raw
    df = pd.read_csv(out["csv"], dtype=str)
    assert list(df.columns) == ["key", "value", "status"] and df["key"].is_unique
    rows = {k: float(v) for k, v in zip(df["key"], df["value"])}
    assert rows["N3.R"] == 32 and rows["S.mem.r15.e.B.AMT.new"] == out["F"][("mem", 15)]["e.B.AMT.new"]
    assert sum(k.startswith("S.") for k in rows) == 3 * 16 * len(out["F"][("mem", 0)]) and not any(".weak" in k or "S.weak" in k for k in rows)


def test_n1_problem_or_leak_stops_write_and_nothing_is_written(out):
    out["mp"].setattr(out["T"], "run", fake_run(out["F"], bad=["mem AM r=0: Н.1 вне ничьих новая ≠ старой побитно"]))
    before = H.sha(out["ck"])
    with pytest.raises(SystemExit):
        out["T"].write()
    assert H.sha(out["ck"]) == before and not out["csv"].exists()

    def leaky(tasks):
        res, sec = fake_run(out["F"])(tasks)
        res[0]["bad_calls"] = 1                                    # чтение проверочного набора
        return res, sec
    out["mp"].setattr(out["T"], "run", leaky)
    with pytest.raises(SystemExit):
        out["T"].write()
    assert H.sha(out["ck"]) == before and not out["csv"].exists()


@pytest.mark.parametrize("what", ["format", "verdict", "reps", "seeds", "nokey"])
def test_refusals_come_before_any_run_and_before_any_write(out, what):
    cp = json.loads(out["ck"].read_text(encoding="utf-8"))
    if what == "format":
        out["ck"].write_text(json.dumps(cp, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    else:
        {"verdict": lambda: cp["S.AC.OR"].update(verdict="не годен"), "reps": lambda: cp["S.AC.OR"].update(reps=8),
         "seeds": lambda: cp["S.AC.OR"].update(seeds=[20261114, 271, 2]), "nokey": lambda: cp.pop("S.AC.OR")}[what]()
        out["ck"].write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    calls, before = [], H.sha(out["ck"])
    out["mp"].setattr(out["T"], "run", fake_run(out["F"], calls=calls))
    with pytest.raises(SystemExit):
        out["T"].write()
    assert calls == [] and H.sha(out["ck"]) == before and not out["csv"].exists()      # счёт не начат, № 174/186


def test_checkpoint_changed_during_count_refuses_without_csv(out):
    def touch():
        cp = json.loads(out["ck"].read_text(encoding="utf-8"))
        cp["S.AC.EXTRA"] = 1
        out["ck"].write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    out["mp"].setattr(out["T"], "run", fake_run(out["F"], mutate=touch))
    with pytest.raises(SystemExit):
        out["T"].write()
    assert not out["csv"].exists() and "S.AC.TUNE" not in json.loads(out["ck"].read_text(encoding="utf-8"))


def test_second_write_is_refused_and_changes_nothing(out):
    out["T"].write()
    before = (H.sha(out["ck"]), H.sha(out["csv"]))
    with pytest.raises(SystemExit):
        out["T"].write()
    assert (H.sha(out["ck"]), H.sha(out["csv"])) == before


def test_main_usage_and_unknown_flag(out):
    assert out["T"].main(["--bogus"]) == 2 and out["T"].main([]) == 2
