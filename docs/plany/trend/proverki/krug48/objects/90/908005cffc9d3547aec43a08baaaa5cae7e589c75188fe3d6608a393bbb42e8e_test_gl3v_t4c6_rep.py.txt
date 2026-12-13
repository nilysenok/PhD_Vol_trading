"""Р5-T4C6R: отчёты цикла 6 — 2×2 (Λ = КЛ0), N на день регистрации, итоговые формулировки, `--write/--check`, отказ на неизвестный флаг, Холм m = 18 в сравнении (98), проверка по снимку при переизданном FIX.
Боевые отчёты не перезаписываются: каталог отчётов подменяется на tmp_path; реестр читается из tmp_path."""
from __future__ import annotations

import contextlib
import inspect
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import series as S
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c9 import repfix9 as FX
from models_v2.gl3v.t4c6 import ladder as LD, rep, rep_cmp as CMP, rep_full as RFU, rep_tab as T, reg as REG, run


def u_of(h: int, chain: list, f=0.9, b0=1.0, simple: bool = False) -> dict:
    sc = {k: {"m17": b0, "d1": b0} for k in ("H", "X", "L", "B0", "C1k")} | {"F": {"m17": f, "d1": f}}
    rows = [dict(role="simple" if simple else "cand", name=chain[0] if chain else "N1", accepted=bool(chain), pass_=bool(chain), reason="", ctl={}, ctl_identical=[], adv=0.1, p_dm=0.01, **{"pass": bool(chain)})]
    return dict(h=h, chain=chain, scores=sc, lam={"B0": None, "F": None}, rows=rows, c2=None, abl=[], diag=[], n_rows=10, power={})


def test_2x2_lambda_is_kl0_cells_equal_and_contributions():
    u = u_of(5, ["RB"], f=0.9)
    g = T.grid_2x2(u["scores"], u["lam"])
    m = g.set_index("cell")["m17"]
    assert m["Λ(B0)"] == m["B0"] and m["Λ(F)"] == m["F"]
    ct = g.attrs["contrib"]
    assert list(ct.values())[0] == pytest.approx(0.0) and list(ct.values())[1] == pytest.approx(-10.0) and list(ct.values())[2] == pytest.approx(-10.0)
    z = T.grid_2x2(u_of(5, [])["scores"] | {"F": {"m17": 1.0, "d1": 1.0}}, {"B0": None, "F": None})
    assert (z["vs_B0_pct"] == 0).all()


def test_verdict_texts_for_empty_step_and_simple_version():
    assert "ни одна ступень не принята" in rep.verdict(u_of(5, [], f=1.0)) and "F ≡ B0" in rep.verdict(u_of(5, [], f=1.0))
    s = rep.verdict(u_of(5, ["RBlin"], simple=True))
    assert "вклад ML не показан" in s and "принята цепочка RBlin" in s and "решение только по full" in s
    assert "D1 над L" in rep.verdict(u_of(1, [], f=1.0)) and "Λ = КЛ0" in s


def test_n_registered_is_on_registration_day_not_live(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    orig = reestr.read
    monkeypatch.setattr(T.reestr, "read", lambda path=p: orig(path))
    base = [("OLD1", 1), ("OLD2", 1)]
    for i, h in base:
        reestr.register(i, "T1", "C1", "dev", "a", "b", "", p, h=h)
    for i, h in LD.all_registered():
        reestr.register(i, "T4", "C6", "dev", "a", "b", "", p, h=h)
    n0 = T.n_registered()
    reestr.register("LATER", "T9", "C9", "dev", "a", "b", "", p, h=1)
    assert T.n_registered() == n0, "строка, дописанная после цикла 6, меняет N закрытого отчёта (класс № 178/215)"
    assert n0 == 36 + 2 + reestr.n_prior()


@pytest.mark.parametrize("argv", [[], ["--chek"], ["--help"], ["--write", "--check"], ["--write", "foo"], ["--check", "dev", "full"], ["write"]])
def test_unknown_flags_refused_without_write(tmp_path, monkeypatch, argv):
    monkeypatch.setattr(rep, "DOC", tmp_path)
    with pytest.raises(SystemExit):
        rep.main(argv)
    assert not list(tmp_path.iterdir())


def test_sync_writes_new_only_and_refuses_changed_content(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "DOC", tmp_path)
    assert rep.sync({"a.md": "x"}, check=False) == [] and (tmp_path / "a.md").read_text() == "x"
    assert rep.sync({"a.md": "y"}, check=False) == ["a.md"] and (tmp_path / "a.md").read_text() == "x", "иное содержимое не перезаписывается"
    assert rep.sync({"a.md": "x"}, check=True) == [] and rep.sync({"a.md": "y", "b.md": "z"}, check=True) == ["a.md", "b.md"] and not (tmp_path / "b.md").exists()


def test_reports_only_write_through_sync():
    for mod in (rep, RFU, CMP, T):
        src = inspect.getsource(mod)
        assert ("write_text" not in src) or mod is rep
    assert inspect.getsource(rep).count("write_text") == 1


def test_real_dev_report_check_is_green_and_has_all_h():
    assert rep.sync(rep.outputs(), check=True) == []
    txt = (rep.DOC / "C6_DEV.md").read_text(encoding="utf-8")
    assert all(f"## h = {h}" in txt for h in LD.HS) and "2×2" in txt and "T4C6" not in txt.split("## h = 1")[0].replace("T4C6*", "")


def test_cmp_holm_uses_declared_m18_not_row_count_and_skips_reference_rows():
    rs = [dict(kind="точная", p1=0.01, p_boot=0.01), dict(kind="справочно", p1=0.5, p_boot=0.5), dict(kind="рекомендованная", p1=0.2, p_boot=0.2), dict(kind="точная")]
    CMP.adjust(rs)
    assert rs[0]["p_holm"] == pytest.approx(0.18) and rs[2]["p_holm"] == pytest.approx(min(1.0, 17 * 0.2)) and "p_holm" not in rs[1] and "p_holm" not in rs[3]
    assert rs[0]["status"] != "подтверждена по принятому критерию", "p Холма 0,18 ≥ 0,05: не подтверждена"


def test_cmp_hybrid_frame_drops_2026_dates_and_keeps_keys():
    key = pd.DataFrame({"date": pd.to_datetime(["2016-12-30", "2017-01-03", "2025-12-30", "2026-01-12"]), "ticker": ["A"] * 4, "y": [1.0, 2.0, 3.0, 4.0], "tp": pd.to_datetime(["2017-01-03"] * 4)})
    fr = CMP.frame(key, np.log([1.0, 2.0, 3.0, 4.0]))[0]
    assert fr["date"].tolist() == list(pd.to_datetime(["2017-01-03", "2025-12-30"])) and np.allclose(fr["f"], [2.0, 3.0]) and np.allclose(fr["rv"], [2.0, 3.0])


def _arch(tmp_path, monkeypatch, tag="ARCH") -> tuple:
    """Фальшивый архив выпуска (три манифеста `FIX_h<h>_r15t.json`), `repfix9.ARH` указывает на него; (пути, sha выпуска как в шапке отчёта)."""
    d = tmp_path / "arhiv"
    d.mkdir()
    for h in (1, 5, 22):
        v = {"h": h, "model": "M", "role": "exact", "series_id": f"{tag}.{h}", "kl": "KL1", "recommended": False, "n_inputs": 3, "series": {}, "numbers": {"m17_dev": 0.5}}
        (d / f"FIX_h{h}_r15t.json").write_text(json.dumps({"release": 7, "commit": "c0ffee00", "versions": [v]}), encoding="utf-8")
    monkeypatch.setattr(FX, "ARH", d)
    paths = FX.archive_paths("r15t")
    return paths, FX.sha_of(paths)


def _cmp_world(tmp_path, monkeypatch, rec, p1=0.5):
    """Отчёт C6 записан при выпуске `rec`; живой sha — другой («newfix»); `rows` — заглушка, фиксирующая, КАКОЙ манифест видят расчёты (снимок и версии)."""
    doc = tmp_path / "doc"
    doc.mkdir()
    monkeypatch.setattr(CMP, "DOC", doc)
    monkeypatch.setattr(rep, "DOC", doc)
    seen = {}

    def rows():
        seen["snap"] = S._SNAP
        seen["ids"] = {h: [v["series_id"] for v in S.fix_versions(h)] for h in (1, 5, 22)}
        return [dict(h=5, model="m", kind="точная", p1=p1, p_boot=0.4)]

    monkeypatch.setattr(CMP, "rows", rows)
    monkeypatch.setattr(CMP, "fix_sha", lambda: rec)
    rep.sync(CMP.outputs(check=False), check=False)                       # запись при выпуске rec
    monkeypatch.setattr(CMP, "fix_sha", lambda: "newfix")                 # FIX переиздан
    seen.clear()
    return seen


def test_cmp_check_recomputes_under_release_archive_when_fix_changed(tmp_path, monkeypatch):
    """Было: при переизданном FIX — сверка md с csv, числа не пересчитывались (`rows` бросал AssertionError, ждали `{}`). Стало: ПЕРЕСЧЁТ под манифестом выпуска с sha шапки (архив);
    сохранено: подделка md/csv обнаруживается (раньше — SystemExit внутри `outputs`, теперь — расхождение в `sync --check`)."""
    paths, rec = _arch(tmp_path, monkeypatch)
    seen = _cmp_world(tmp_path, monkeypatch, rec)
    out = CMP.outputs(check=True)
    assert out and f"sha {rec}" in out["C6_CMP.md"] and "newfix" not in out["C6_CMP.md"], "в шапке — sha выпуска отчёта, не живой"
    assert seen["snap"] is not None and seen["ids"] == {1: ["ARCH.1"], 5: ["ARCH.5"], 22: ["ARCH.22"]}, "расчёт видит манифест выпуска (архив), не живой"
    assert S._SNAP is None, "снимок снят после пересчёта"
    assert rep.sync(out, check=True) == []
    monkeypatch.setattr(CMP, "rows", lambda: [dict(h=5, model="m", kind="точная", p1=0.01, p_boot=0.4)])  # числа в архиве выпуска иные — пересчёт это видит (раньше сверка md/csv пропускала)
    assert rep.sync(CMP.outputs(check=True), check=True) == ["C6_CMP.csv", "C6_CMP.md"]
    monkeypatch.setattr(CMP, "rows", lambda: [dict(h=5, model="m", kind="точная", p1=0.5, p_boot=0.4)])
    (CMP.DOC / "C6_CMP.md").write_text((CMP.DOC / "C6_CMP.md").read_text(encoding="utf-8") + "\nпривкус\n", encoding="utf-8")
    assert rep.sync(CMP.outputs(check=True), check=True) == ["C6_CMP.md"]


def test_cmp_check_refuses_without_release_archive(tmp_path, monkeypatch):
    """Нет архива выпуска с записанным sha — отказ `FixNotFound` (не живой манифест и не сверка md/csv)."""
    _, rec = _arch(tmp_path, monkeypatch)
    _cmp_world(tmp_path, monkeypatch, rec)
    (tmp_path / "arhiv2").mkdir()
    monkeypatch.setattr(FX, "ARH", tmp_path / "arhiv2")
    with pytest.raises(FX.FixNotFound):
        CMP.outputs(check=True)


@pytest.mark.parametrize("mutant", ["resolve_live", "no_snapshot"])
def test_cmp_mutants_reading_live_or_without_snapshot_are_caught(tmp_path, monkeypatch, mutant):
    """Мутанты: (resolve_live) выпуск находится как «живой» (`FX.resolve` → живые пути); (no_snapshot) `use_snapshot` пуст.
    Расчёт видит живой манифест, а не архив: предикат честной версии (`ids == архив`) ложен — тест выше упал бы."""
    _, rec = _arch(tmp_path, monkeypatch)
    seen = _cmp_world(tmp_path, monkeypatch, rec)
    if mutant == "resolve_live":
        monkeypatch.setattr(CMP.FX, "resolve", lambda sha: FX.live_paths())
    else:
        monkeypatch.setattr(CMP.S, "use_snapshot", lambda snap: contextlib.nullcontext())
    CMP.outputs(check=True)
    assert seen["ids"][5] != ["ARCH.5"]
    assert (seen["snap"] is None) == (mutant == "no_snapshot")


def test_full_inputs_need_full_file_when_accepted_and_b0_must_match(tmp_path, monkeypatch):
    u = u_of(22, ["ZY"])
    monkeypatch.setattr(run, "OUT", tmp_path)
    with pytest.raises(C2.NotFrozen):
        RFU.inputs(22, u)
    snap = pickle.load(open(run.RI.c5_snap(22), "rb"))[1]["B0"]
    pickle.dump({"series": {"B0": np.asarray(snap) + 1.0, "F": snap}}, open(run.full_path(22), "wb"))
    with pytest.raises(C2.SpecMismatch):
        RFU.inputs(22, u)
    pickle.dump({"series": {"B0": np.asarray(snap), "F": np.asarray(snap) - 0.1}}, open(run.full_path(22), "wb"))
    key, ser = RFU.inputs(22, u)
    assert np.allclose(ser["F"], np.asarray(snap) - 0.1) and np.array_equal(ser["B0"], snap) and len(key) == len(snap)
    assert np.array_equal(RFU.inputs(22, u_of(22, []))[1]["F"], snap), "ничего не принято: F ≡ B0"


def test_cards_have_coder_ladder_section_and_reg_ids_match_cards_numbers():
    for h, n in ((1, 11), (5, 14), (22, 11)):
        txt = (REG.card(h)).read_text(encoding="utf-8")
        assert txt.lower().count("правка кодера: окончательная лестница") == 1 and f"**{n} пар" in txt and len(LD.ids(h)) == n
