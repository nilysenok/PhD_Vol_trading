"""AC-SYN-T, тестировщик: запись `ac_freeze.write` и `--check` (S_AC_SPEC разд. 7; GATES_AC F.G1): отказы — до первой записи (№ 174/186), слияние ключа (чужие ключи побитно те же, формат indent 1 + sort_keys),
содержимое ключа независимо пересчитывается из файлов и `S.AC.OR` / `S.AC.TUNE`; `--check` только читает (sha CHECKPOINT до/после), ловит устаревший коммит и грязные файлы. Всё на копии CHECKPOINT в tmp;
`AF.modules/dirty/commit` подменены (git и замыкание проверены в `test_s18_ac_freeze_core.py`). Боевой CHECKPOINT — sha до/после."""
import json

import pytest

import s18_ac_syn_helpers as H


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


MODS = ["models_v2/s18/ac_syn.py", "models_v2/s18/ac_syn_der.py", "models_v2/s18/ac_world.py"]


@pytest.fixture()
def fx(tmp_path, monkeypatch):
    AF = H.freeze()
    from models_v2.s18 import r_reg as RR
    real = H.sha(H.CKPT)
    ck = H.copy_ckpt(tmp_path)
    cp = json.loads(ck.read_text(encoding="utf-8"))
    cp.pop("S.AC.FREEZE", None)
    cp.pop("S.AC.SYN", None)
    ck.write_text(RR._dump(cp), encoding="utf-8")
    monkeypatch.setattr(AF, "CKPT", ck)
    monkeypatch.setattr(AF, "modules", lambda: list(MODS))
    monkeypatch.setattr(AF, "dirty", lambda rels: [])
    head = AF.commit()                                                 # настоящий коммит harj-x1 (для проверки «предок»)
    assert len(head) == 40
    monkeypatch.setattr(AF, "commit", lambda: head)
    yield dict(AF=AF, ck=ck, cp=cp, RR=RR, mp=monkeypatch)
    assert H.sha(H.CKPT) == real


def test_write_merges_key_with_independent_content(fx):
    AF, cp0 = fx["AF"], fx["cp"]
    key = AF.write()
    txt = fx["ck"].read_text(encoding="utf-8")
    cp = json.loads(txt)
    assert txt == json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False) and {k: v for k, v in cp.items() if k != "S.AC.FREEZE"} == cp0 and cp["S.AC.FREEZE"] == key
    o, tn = cp0["S.AC.OR"], cp0["S.AC.TUNE"]
    assert key["commit"] == AF.commit() and key["branch"] == "harj-x1" and set(key["modules"]) == set(MODS) and all(key["modules"][m] == H.sha(H.ROOT / m) for m in MODS)
    assert {k.rsplit("/", 1)[-1]: v for k, v in key["specs"].items()} == {n: H.sha(H.ROOT / "docs/otchety/harj_struct" / n) for n in ("S_AC_SPEC.md", "S_AC_SPEC_ADD.md")}
    assert key["R"] == tn["R"] == 96 and key["seeds"] == dict(tune=[20261114, 271, 1], valid=[20261114, 271, 2]) and key["seeds"]["tune"] != key["seeds"]["valid"]
    assert key["thresholds"] == dict(share_min=0.10, null_min_pct=-0.15, z=1.645, hi_lt=0.0)
    assert key["g_full"] == {s: (o["weak"]["g_full"] if s == "weak" else o["g_full"][s]) for s in ("mem", "int", "rob", "weak")}
    assert key["g_A"] == {s: (o["weak"]["g_A"] if s == "weak" else o["g_A"][s]) for s in ("mem", "int", "rob", "weak")}
    assert key["theta_or"]["mem"] == list(o["theta_or"]["mem"]) and key["theta_star"]["weak"] == list(o["weak"]["theta"]) and not fx["ck"].with_suffix(".json.tmp").exists()


@pytest.mark.parametrize("what", ["exists", "or_verdict", "tune_n1", "no_tune", "dirty", "format", "no_or_weak"])
def test_write_refusals_leave_checkpoint_untouched(fx, what):
    AF, cp = fx["AF"], json.loads(fx["ck"].read_text(encoding="utf-8"))
    if what == "dirty":
        fx["mp"].setattr(AF, "dirty", lambda rels: [rels[0]])
    elif what == "format":
        fx["ck"].write_text(json.dumps(cp, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    else:
        {"exists": lambda: cp.update({"S.AC.FREEZE": {"x": 1}}), "or_verdict": lambda: cp["S.AC.OR"].update(verdict="AC-DEC-0п"), "tune_n1": lambda: cp["S.AC.TUNE"].update(n1_ok=False),
         "no_tune": lambda: cp.pop("S.AC.TUNE"), "no_or_weak": lambda: cp["S.AC.OR"].pop("weak")}[what]()
        fx["ck"].write_text(fx["RR"]._dump(cp), encoding="utf-8")
    before = H.sha(fx["ck"])
    with pytest.raises(SystemExit):
        AF.write()
    assert H.sha(fx["ck"]) == before and not fx["ck"].with_suffix(".json.tmp").exists()


@pytest.fixture()
def frozen(fx):
    AF = fx["AF"]
    fx["mp"].setattr(AF, "modules", lambda: list(MODS))
    AF.write()
    return fx


def check_rc(fx, capsys):
    before = H.sha(fx["ck"])
    rc = fx["AF"].main(["--check"])
    assert H.sha(fx["ck"]) == before                                  # --check не пишет
    return rc, capsys.readouterr().out


def test_check_ok_on_fresh_freeze_and_reads_only(frozen, capsys):
    rc, out = check_rc(frozen, capsys)
    assert rc == 0 and "--check: ok" in out


def test_check_catches_dirty_files_stale_commit_missing_key_and_changed_module(frozen, capsys, tmp_path):
    AF = frozen["AF"]
    frozen["mp"].setattr(AF, "dirty", lambda rels: [rels[0]])
    rc, out = check_rc(frozen, capsys)
    assert rc == 1 and "не в harj-x1 или отличается" in out
    frozen["mp"].setattr(AF, "dirty", lambda rels: [])
    cp = json.loads(frozen["ck"].read_text(encoding="utf-8"))
    cp["S.AC.FREEZE"]["commit"] = "0" * 40                                   # не предок harj-x1
    frozen["ck"].write_text(frozen["RR"]._dump(cp), encoding="utf-8")
    rc, out = check_rc(frozen, capsys)
    assert rc == 1 and "не предок" in out
    cp["S.AC.FREEZE"]["commit"] = AF._git("rev-parse", "harj-x1")
    cp["S.AC.FREEZE"]["modules"][MODS[0]] = "0" * 64                         # модуль правили после заморозки
    frozen["ck"].write_text(frozen["RR"]._dump(cp), encoding="utf-8")
    rc, out = check_rc(frozen, capsys)
    assert rc == 1 and MODS[0] in out
    cp.pop("S.AC.FREEZE")
    frozen["ck"].write_text(frozen["RR"]._dump(cp), encoding="utf-8")
    rc, out = check_rc(frozen, capsys)
    assert rc == 1 and "нет ключа S.AC.FREEZE" in out


def test_main_usage_and_unknown_flag(fx):
    assert fx["AF"].main(["--bogus"]) == 2 and fx["AF"].main([]) == 2
