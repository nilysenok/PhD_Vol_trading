"""AB, Т-А2: `dab_rule.load` — sha входов (CARD разд. 5), d, t⁺ и rv всех рядов = rck побитно, RG-e = switch(метка, DRe, W9) побитно, число строк (CARD разд. 9 «inputs», GATES_KA2 G4).
Читатель подменён синтетическими файлами во временной папке (`INPUTS`, `RG_DOC`, `N_D` модуля подменяются на время вызова; sha — от синтетики); реальные входы и колонка rv реальных файлов не читаются."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import s18_dab_rule_helpers as X

from models_v2.s18 import dab_rule as R
from models_v2.s18 import drg_rule as GR

guard = X.guard
N = 130
OTHER = ("W8U", "W1A", "W6Q2", "wk", "wdr")


def fake(edit=None, after=None):
    """Корень с синтетическими входами. edit(frames) меняет кадры до подсчёта sha (sha согласованы), after(root, inputs, rgdoc) — после (sha ≠ файлам)."""
    r, rng = X.newroot("load"), np.random.default_rng(49920)
    dd = pd.bdate_range("2021-01-04", periods=N + 1).to_numpy("datetime64[ns]")
    d, tp = dd[:N], dd[1:]
    rv, w9, de = np.exp(rng.normal(-0.2, 0.5, N)), np.exp(0.3 * rng.standard_normal(N)), np.exp(0.3 * rng.standard_normal(N))
    top = GR.labels(d, tp, rv)["top"]
    assert 5 <= top.sum() < N - 60, "синтетика: метка вырождена"
    fr = {"rck": pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=w9)), "W9": pd.DataFrame(dict(d=d, t_plus=tp, F=w9)),
          "DRe": pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=de)), "RGe": pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=np.where(top, de, w9)))}
    if edit:
        edit(fr)
    (r / "in").mkdir()
    inputs = {}
    for k in ("rck", "W9", "DRe", "RGe"):
        fr[k].to_parquet(r / "in" / (k + ".parquet"), index=False)
        inputs[k] = ("in/%s.parquet" % k, X.sha(r / "in" / (k + ".parquet")))
    for k in OTHER:
        (r / "in" / (k + ".bin")).write_bytes(k.encode())
        inputs[k] = ("in/%s.bin" % k, X.sha(r / "in" / (k + ".bin")))
    doc = r / "in/RG_SERIES.json"
    doc.write_text(json.dumps({"sha256": {"series": {"RG-e": inputs["RGe"][1]}}}), encoding="utf-8")
    rgdoc = ("in/RG_SERIES.json", X.sha(doc))
    if after:
        after(r, inputs, rgdoc)
    return r, inputs, rgdoc, dict(d=d, tp=tp, rv=rv, w9=w9, de=de, top=top)


def call(mod, case, n_d: int = N):
    r, inputs, rgdoc, ref = case
    with X.patched(mod, INPUTS=inputs, RG_DOC=rgdoc, N_D=n_d):
        return mod.load(mod.Paths(r)), ref


def _set(k, col, i, f):
    def e(fr):
        fr[k].loc[i, col] = f(fr[k].loc[i, col])
    return e


def _doc_wrong_rge(r, inputs, rgdoc):
    (r / "in/RG_SERIES.json").write_text(json.dumps({"sha256": {"series": {"RG-e": "0" * 64}}}), encoding="utf-8")


def _doc_changed(r, inputs, rgdoc):
    (r / "in/RG_SERIES.json").write_text((r / "in/RG_SERIES.json").read_text(encoding="utf-8") + " ", encoding="utf-8")


def _other_changed(r, inputs, rgdoc):
    (r / "in/wk.bin").write_bytes(b"wk-changed")


def scen_load(mod) -> None:
    D, ref = call(mod, fake())
    assert D["d"].tobytes() == ref["d"].tobytes() and D["tp"].tobytes() == ref["tp"].tobytes() and D["rv"].tobytes() == ref["rv"].tobytes(), "d, t⁺, rv = rck"
    assert D["W9"].tobytes() == ref["w9"].tobytes() and D["DRe"].tobytes() == ref["de"].tobytes() and D["RG"].tobytes() == np.where(ref["top"], ref["de"], ref["w9"]).tobytes(), "W9, DRe, RG-e"
    assert len(D["shas"]) == 10, "sha входов и документа RG"
    bad = {
        "RG-e ≠ switch(метка, DRe, W9)": fake(_set("RGe", "F", 40, lambda v: v * 1.01)),
        "rv DRe ≠ rck": fake(_set("DRe", "rv", 3, lambda v: v * 1.01)),
        "rv RG-e ≠ rck": fake(_set("RGe", "rv", 9, lambda v: v * 1.01)),
        "d W9 ≠ rck": fake(_set("W9", "d", 3, lambda v: v + pd.Timedelta(days=1))),
        "t_plus RG-e ≠ rck": fake(_set("RGe", "t_plus", 8, lambda v: v + pd.Timedelta(hours=1))),
        "t_plus DRe ≠ rck": fake(_set("DRe", "t_plus", 8, lambda v: v + pd.Timedelta(hours=1))),
        "sha чужого входа": fake(after=_other_changed),
        "sha RG_SERIES.json изменён": fake(after=_doc_changed),
        "sha RG-e в RG_SERIES.json чужой": fake(after=_doc_wrong_rge),
    }
    for nm, case in bad.items():
        r, inputs, rgdoc, _ = case
        if nm == "sha RG-e в RG_SERIES.json чужой":                            # документ согласован по sha файла, но называет другой sha RG-e
            rgdoc = ("in/RG_SERIES.json", X.sha(r / "in/RG_SERIES.json"))
            case = (r, inputs, rgdoc, _)
        X.refuses(lambda: call(mod, case), nm)
    X.refuses(lambda: call(mod, fake(), n_d=N + 1), "число строк rck ≠ N_D")


def test_load_honest():
    scen_load(R)


MUT = [
    ("load_sha_inputs_ignored", [("if sha(p) != INPUTS[k][1]:", "if False:")]),
    ("load_doc_sha_ignored", [("if sha(ps.rgdoc) != RG_DOC[1] or json.loads", "if json.loads")]),
    ("load_doc_rge_sha_ignored", [(' or json.loads(ps.rgdoc.read_text(encoding="utf-8")).get("sha256", {}).get("series", {}).get("RG-e") != INPUTS["RGe"][1]:', ":")]),
    ("load_switch_not_checked", [('if not _beq(GR.switch(GR.labels(d, tp, rv)["top"], out["DRe"], out["W9"])[0], out["RG"]):', "if False:")]),
    ("load_rv_not_compared", [('(k == "W9" or _beq(a["rv"].to_numpy(np.float64), rv))', "True")]),
    ("load_d_not_compared", [('_beq(_ns(a["d"]), d) and ', "")]),
    ("load_tplus_not_compared", [('_beq(_ns(a["t_plus"]), tp) and ', "")]),
    ("load_nd_not_checked", [("if len(d) != N_D:", "if False:")]),
]


@pytest.mark.parametrize("tag,pairs", MUT, ids=[m[0] for m in MUT])
def test_mutant_caught(tag, pairs):
    X.caught(scen_load, pairs, tag)
