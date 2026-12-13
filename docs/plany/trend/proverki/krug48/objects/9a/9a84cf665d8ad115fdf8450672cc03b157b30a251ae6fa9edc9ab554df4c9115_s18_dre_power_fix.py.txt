"""KT: общие фикстуры для `tests/test_s18_dre_power_{comp,io}.py` (тестов здесь нет): `synth` — настоящий `compute` на синтетике 2198 дат (один раз на модуль); `env` — tmp-корень с KRITERII.md из пустых блоков."""
import pytest

import s18_dre_power_helpers as H

P = H.P
BLOCKS = ("recon", "sigma", "precision", "power_act", "power_act_noday", "nreq", "horizon", "procedure", "nh")


def doc_text(body: str = "") -> str:
    return "# KRITERII (тест)\n" + "".join("<!-- dre_power:%s -->\n%s<!-- /dre_power:%s -->\n" % (b, body, b) for b in BLOCKS)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """(res, L, tp, act): настоящий `compute` на синтетике; сверка с файлами T1/T3 заменена пустышками (на синтетике сверять не с чем)."""
    root = tmp_path_factory.mktemp("kt")
    ps = H.fake_ps(root)
    L, tp, act = H.syn_series()
    mp = pytest.MonkeyPatch()
    mp.setattr(P, "load", lambda ps_=None: dict(L=L, tp=tp, act=act, inputs={"data/a.parquet": "abc"}, root=root, ps=ps))
    mp.setattr(P, "recon", lambda *a: None)
    mp.setattr(P, "tie_t3", lambda *a: None)
    d = root / P.OUT
    d.mkdir(parents=True)
    for n in ("DRE_HIST_T1.csv", "DRE_HIST_T3.csv"):
        (d / n).write_text("заглушка " + n, encoding="utf-8")
    res = P.compute(ps)
    mp.undo()
    return res, L, tp, act


@pytest.fixture
def env(tmp_path, monkeypatch, synth):
    res = dict(synth[0])
    ps = H.fake_ps(tmp_path)
    res["root"], res["ps"] = tmp_path, ps
    d = tmp_path / P.OUT
    d.mkdir(parents=True)
    for n in ("DRE_HIST_T1.csv", "DRE_HIST_T3.csv"):
        (d / n).write_text("заглушка " + n, encoding="utf-8")
    (d / P.DOC_NAME).write_text(doc_text(), encoding="utf-8")
    monkeypatch.setattr(P, "compute", lambda ps_=None: res)
    return ps, res, d, tmp_path
