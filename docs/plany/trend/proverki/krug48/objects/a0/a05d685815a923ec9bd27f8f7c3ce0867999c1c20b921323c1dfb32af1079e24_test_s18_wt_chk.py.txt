"""W8-T, проверки тестировщика скрипта допуска `wt_chk` и документов на честном коде (мутанты — `test_s18_wt_chk_mut.py`).
Seeds тестировщика 67401…67405 (допуск на tmp_path с подменой `_pre`, без расчёта) — см. `tests/wt_tlib.py`. Реальный `--admit`/`--run` не вызываются; существующий ADMIT.json/ADMIT.lock не правятся.
Проверяется: замок до расчёта и отказ повтора; seeds 54000…54999 — только в `CFG["admit"]` (AST всех wt_*.py, режимы `--pre`/`--smoke`); пороги; sha-замыкание; режим только чтение; ADMIT.json (заморозка); REG / карточка."""
from __future__ import annotations

import ast
import hashlib
import json

import pytest

import test_s18_wq_ver as QV
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wt_chk as CH0
from models_v2.s18 import wt_walk as T0
from wt_tlib import ROOT, SRC, mp, refuses

TD = ROOT / "docs/otchety/harj_struct/W8/T"
RANGE = range(54000, 55000)
ADM = [(54000, 54049, 50), (54100, 54119, 20), (54200, 54209, 10), (54300, 54309, 10)]
SMK = [(64700, 64749), (64800, 64819), (64850, 64859), (64870, 64879)]


def a_admit(CH, fn, tmp, mpa):
    """Замок до расчёта (виден в момент `_pre`), формат и sha замка, исключение оставляет замок, повтор и существующий результат — отказ до расчёта."""
    calls, seen = [], []
    out, lock = tmp / "A.json", tmp / "A.lock"
    mpa.setattr(CH, "snapshot", lambda: {})
    mpa.setattr(CH, "_pre", lambda: (calls.append(1), seen.append(lock.exists()), (_ for _ in ()).throw(SystemExit("сбой")))[2])
    cfg = dict(null=tuple(range(67401, 67406)))
    refuses(fn, cfg, out, lock)
    assert lock.exists() and not out.exists() and calls == [1] and seen == [True], "замок не до расчёта или не оставлен после исключения"
    rec = json.loads(lock.read_text(encoding="utf-8"))
    assert rec["v"] == "wt-lock-1" and rec["seeds"] == {"null": [67401, 67405]} and set(CH.FILES_FIX) <= set(rec["sha256"]["files"]) and rec["sha256"]["closure"], "содержимое замка"
    refuses(fn, cfg, out, lock)
    assert calls == [1], "повторный запуск посчитал"
    out2, lock2 = tmp / "B.json", tmp / "B.lock"
    out2.write_text("исходное", encoding="utf-8")
    refuses(fn, cfg, out2, lock2)
    assert out2.read_text(encoding="utf-8") == "исходное" and not lock2.exists() and calls == [1], "результат переписан или расчёт запущен"


def a_seeds(CH, src=None):
    """Пороги; seeds допуска — ровно 54000…54049 / 54100…54119 / 54200…54209 / 54300…54309; в других режимах и в литералах вне CFG["admit"] чисел 54000…54999 нет."""
    assert (CH.B8_MAX, CH.NZ_MIN, CH.CROSS_MIN, CH.COS_MIN, CH.SIGN_MIN, CH.N_B8) == (0.50, 0.40, 0.20, 0.80, 0.90, 5)
    assert (CH.TOL_BIG, CH.TOL_AX, CH.TOL_DIAG, CH.TOL_GRAD, CH.TAUT) == (1e-8, 1e-12, 1e-8, 1e-6, 0.01)
    adm = CH.CFG["admit"]
    assert list(adm) == ["null", "r1", "quad", "lin"] and [(v[0], v[-1], len(v)) for v in adm.values()] == ADM and all(list(v) == list(range(v[0], v[-1] + 1)) for v in adm.values())
    assert [(v[0], v[-1]) for v in CH.CFG["smoke"].values()] == SMK and not {s for v in CH.CFG["smoke"].values() for s in v} & set(RANGE)
    assert min(CH.PRE_NULL, CH.PRE_R1, CH.PRE_PIT) >= 60000 and not {CH.PRE_NULL, CH.PRE_R1, CH.PRE_PIT} & set(RANGE)
    for f in ("wt_model", "wt_walk", "wt_syn", "wt_chk"):
        text = src if (src is not None and f == "wt_chk") else (SRC / (f + ".py")).read_text(encoding="utf-8")
        tree = ast.parse(text)
        ok = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "admit" for k in n.keys):
                i = next(i for i, k in enumerate(n.keys) if isinstance(k, ast.Constant) and k.value == "admit")
                ok |= {id(x) for x in ast.walk(n.values[i])}
        bad = [x.value for x in ast.walk(tree) if isinstance(x, ast.Constant) and isinstance(x.value, int) and x.value in RANGE and id(x) not in ok]
        assert not bad, "%s: числа диапазона допуска вне CFG['admit']: %s" % (f, bad)


def a_modes(CH, tmp, mpa):
    """Режимы --pre / --smoke: только чтение (запись в выходы T или документы W8/T ловится, rc 1); --smoke считает на seeds разработки; --pre syn не вызывает."""
    for m, d in ((CH.WK, "k"), (CH.W, "p"), (CH.Q, "q"), (CH.T, "t")):
        mpa.setattr(m, "OUT", tmp / d)
        (tmp / d).mkdir()
    (tmp / "docs").mkdir()
    mpa.setattr(CH, "OUTD", tmp / "docs")
    rec, w = [], {"t": tmp / "t" / "x.txt", "d": tmp / "docs" / "notes.md"}
    mpa.setattr(CH, "syn", lambda cfg: (rec.append(cfg), ([], {}))[1])
    mpa.setattr(CH, "CHECKS", {"clean": lambda: []})
    assert CH.main(["--pre"]) == 0 and rec == [], "--pre: чистая проверка отказана или считал syn"
    for k, p in w.items():
        mpa.setattr(CH, "CHECKS", {"writer": lambda p=p: (p.write_text("x", encoding="utf-8"), [])[1]})
        assert CH.main(["--pre"]) == 1, "запись в %s не поймана режимом «только чтение»" % k
    assert CH.main(["--smoke"]) in (0, 1) and rec and rec[-1] == CH.CFG["smoke"] and not {s for v in rec[-1].values() for s in v} & set(RANGE), "--smoke не на seeds разработки"


def a_files(CH):
    need = {"models_v2/s18/wt_%s.py" % x for x in ("model", "walk", "syn", "chk")} | {"docs/otchety/harj_struct/W8/T/%s" % x for x in ("CARD.md", "REG.json", "GATES.md", "DIFF.md")}
    assert need <= set(CH.FILES_FIX) and all((ROOT / f).exists() for f in need)
    cl = CH.closure()
    must = {"models_v2/s18/wt_model.py", "models_v2/s18/wt_walk.py", "models_v2/s18/wt_syn.py", "models_v2/s18/w1_reg_w2.py", "models_v2/s18/wk_walk.py", "models_v2/s18/r_loss.py"}
    must |= {str(p.relative_to(ROOT)) for p in (WKD.OUT, CH.WFD.RCK)}
    assert must <= set(cl) and all(len(h) == 64 for h in cl.values()), "замыкание импортов неполно"


def a_frozen(rec=None):
    """ADMIT.json: допуск пройден, только чтение, отказов нет, seeds = объявленные, числа условий внутри порогов; sha файлов и замыкания = текущие (после допуска не менялось)."""
    rec = rec or json.loads((TD / "ADMIT.json").read_text(encoding="utf-8"))
    assert rec["admitted"] is True and rec["read_only"] is True and rec["fail"] == {} and rec["v"] == "wt-admit-1"
    assert rec["seeds"] == {k: [a, b] for k, (a, b, _) in zip(("null", "r1", "quad", "lin"), ADM)}
    r = rec["result"]
    assert r["null_T1"]["b8_seeds"] == list(range(54000, 54005)) and r["null_T1"]["b8"] <= 0.50 and r["null_T1"]["mean_all"] <= 0.50 and r["r1"]["nz_share"] >= 0.40
    assert r["r1"]["cross_share"] >= 0.20 and r["r1"]["cos_mean"] >= 0.80 and r["r1"]["sign_share"] >= 0.90
    w2 = "models_v2/s18/w1_reg_w2.py"
    cur = lambda f, h: h if f == w2 and QV.frozen_w2_ok((ROOT / f).read_bytes(), h) else hashlib.sha256((ROOT / f).read_bytes()).hexdigest()  # noqa: E731
    bad = [f for part in ("files", "closure") for f, h in rec["sha256"][part].items() if cur(f, h) != h]      # обе части отдельно (ключи пересекаются)
    assert not bad, "изменено после допуска: %s" % bad


def a_reg(card=None, reg=None):
    card = card if card is not None else (TD / "CARD.md").read_bytes()
    reg = reg or json.loads((TD / "REG.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in reg["rows"]] == [v["id"] for v in T0.VARS.values()] and 1 <= len(reg["rows"]) <= 4
    assert [(r["role"], r.get("kind")) for r in reg["rows"]] == [("main", None), ("abl", "off"), ("ctrl", "retrain")]
    assert reg["card_sha256"] == hashlib.sha256(card).hexdigest()
    assert "не независимое подтверждение" in card.decode("utf-8") and "не независимое подтверждение" in reg["note"]


def test_honest_admit(tmp_path, monkeypatch):
    a_admit(CH0, CH0.admit, tmp_path, monkeypatch)


def test_honest_modes(tmp_path, monkeypatch):
    a_modes(CH0, tmp_path, monkeypatch)


@pytest.mark.parametrize("fn", [a_seeds, a_files], ids=lambda f: f.__name__)
def test_honest(fn):
    fn(CH0)


@pytest.mark.parametrize("fn", [a_frozen, a_reg], ids=lambda f: f.__name__)
def test_honest_docs(fn):
    fn()


def test_real_admit_refused_and_unchanged():
    if not (CH0.ADMIT.exists() or CH0.LOCK.exists()):
        pytest.skip("ни ADMIT.json, ни ADMIT.lock — вызов запустил бы реальный допуск")
    h = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (CH0.ADMIT, CH0.LOCK) if p.exists()]
    mp(CH0.admit, CH0.CFG["admit"], CH0.ADMIT, CH0.LOCK)
    assert h == [hashlib.sha256(p.read_bytes()).hexdigest() for p in (CH0.ADMIT, CH0.LOCK) if p.exists()]
