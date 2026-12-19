"""One immutable DEV run, or an exact replay with no new trial IDs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np

from models_v2.gl3v.gibrid import options_quality_io841 as io
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_evaluate as ref
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import NAMES, schedule
from . import model, verify, score

HERE = Path(__file__).resolve().parent
OLD = ref.DOC / "deep_842/data_polish2"
OUT = HERE / "results"
FROZEN = {
    "PLAN.md": "b6c65b0f7672efd458dbd8324db64ecafe0049a1beabbe4f2ca775bc81f1cdb5",
    "model.py": "00fd7c6c6df0d84b544639734afd8d69d547e3ac735eb9cc4a3be02a294c7b2e",
    "verify.py": "f3ff2bac01f09b2f34816c364cbedc7d76ac2b087bf293f4e5328a16d01c9f3c",
}
PRIOR = "08571bccb8d4011b48693b07cc80613806e0f9dbb7987c82d4626cf37d92901a"
CONFIG = "cbf540ba3e11c164df8e6720248fa10d8a7ff0652a0a5be59a9e4615490575e0"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def preflight():
    hashes = {}
    for filename in [*FROZEN, "run.py", "score.py"]:
        ref.frozen(HERE / filename)
        hashes[filename] = ref.digest(HERE / filename)
    require(all(hashes[f] == sha for f, sha in FROZEN.items()), "CARD_CHANGED")
    require(ref.digest(ref.CONFIG) == CONFIG, "OLD_CONFIG")
    cfg = json.loads(ref.CONFIG.read_text())
    for name, sha in cfg["runtime_sha256"].items():
        require(ref.digest(ref.REPO / name) == sha, name)
    receipt = OLD / "QUALITY_RECEIPT.json"
    require(ref.digest(receipt) == PRIOR, "COUNTER_ANCHOR")
    q = json.loads(receipt.read_text())
    require(q["counter_after"] == 229949 and q["ledger_rows"] == 1404, "COUNTER")
    for f, sha in {**q["outputs_sha256"], "EXPOSURE.jsonl": q["exposure_sha256"]}.items():
        require(ref.digest(OLD / f) == sha, f)
    exposure = {r["key"]: r for r in map(json.loads, (OLD / "EXPOSURE.jsonl").read_text().splitlines())}
    inputs = ref.metadata(cfg, "old_reference")
    heads = ref.metadata(cfg, "old_heads")["arrays"]
    lineage = ref.metadata(cfg, "lineage")["records"]
    domain = schedule()
    require(len(domain) == 54 and domain.keys() == exposure.keys() == heads.keys()
            == inputs["arrays"].keys() == lineage.keys(), "DEV54")
    for key in domain:
        files = [*inputs["arrays"][key].values(), lineage[key]["civil_native"],
                 dict(path="early_841_heads/" + heads[key]["file"], sha256=heads[key]["sha256"])]
        for row in files:
            require(ref.digest(ref.DOC / row["path"]) == row["sha256"], row["path"])
    return hashes, exposure, inputs, heads, lineage


def clock(meta, s, y, v):
    valid = y > 0
    require(y.shape == v.shape == (len(s), 17) and not np.isinf(y).any()
            and valid.any(0).all(), "LABEL_DOMAIN")
    require(not np.isnat(s).any() and (s[1:] > s[:-1]).all()
            and (s >= meta["cut"]).all() and (s <= meta["end"]).all(), "ORIGIN")
    require(((s[:, None] < v) & (v <= meta["end"]))[valid].all(), "MATURITY")
    if "Q" in meta["block"]:
        quarter = s.astype("datetime64[M]").astype(int) // 3
        require((quarter == meta["cut"].astype("datetime64[M]").astype(int) // 3).all(),
                "CALENDAR_QUARTER")


def read(key, meta, exposure, inputs, heads, lineage):
    names, s, y, x = io.load(key, inputs["arrays"][key], heads[key], lineage[key],
                             inputs["old840_exposure"][key])
    require(tuple(names) == NAMES and io.values_hash(y) == exposure["labels_sha256"], key)
    for rule, array in x.items():
        require(array.shape == y.shape and np.isfinite(array).all() and (array > 0).all()
                and io.values_hash(array) == exposure["forecasts_sha256"][rule], (key, rule))
        array.setflags(write=False)
    native = lineage[key]["civil_native"]
    with np.load(ref.DOC / native["path"], allow_pickle=False) as data:
        for field in ("cut", "end"):
            np.testing.assert_array_equal(data[field], meta[field])
        v = data["v"].copy()
    clock(meta, s, y, v)
    for a in (s, y, v):
        a.setflags(write=False)
    return x, s, y, v


def compare(first, second, key):
    require(first.shape == second.shape and np.isfinite(first).all() and np.isfinite(second).all()
            and (first > 0).all() and (second > 0).all(), ("FORECAST_DOMAIN", key))
    absolute, relative = np.max(abs(first - second)), np.max(abs(first / second - 1))
    require(max(absolute, relative) <= 1e-11, ("FORECAST_REPLAY", key, absolute, relative))
    return float(absolute), float(relative)


def issue_all(out, exposure, inputs, heads, lineage):
    history, prior_end = defaultdict(list), {}
    packets, records = {}, {}
    # schedule() enumerates each branch in calendar order including its outer year last.
    for key, m in schedule().items():
        x, s, y, v = read(key, m, exposure[key], inputs, heads, lineage)
        task = m["tag"], m["h"]
        hist = history[task]
        if hist:
            require(prior_end[task] < m["cut"], "QUARTER_NOT_CLOSED")
        pred, prior = model.issue(x, hist)
        independent = verify.forecast(x, s, m["h"], hist)
        require(pred.shape == (40, len(s), 17), "ISSUE_SHAPE")
        absolute, relative = compare(pred, independent, key)
        # Truncation and future mutation are separate tests on the released input clock.
        n = len(s) // 2
        short = {k: a[:n] for k, a in x.items()}
        np.testing.assert_array_equal(pred[:, :n], model.issue(short, hist)[0])
        changed = {k: a.copy() for k, a in x.items()}
        for i, a in enumerate(changed.values()):
            a[n:] *= 2 + i
        np.testing.assert_array_equal(pred[:, :n], model.issue(changed, hist)[0][:, :n])
        np.testing.assert_array_equal(independent[:, :n], verify.forecast(short, s[:n], m["h"], hist))
        pred.setflags(write=False)
        independent.setflags(write=False)
        packets[key] = (x, y, v, pred, independent, prior)
        records[key] = dict(history_quarters=len(hist), n=int((y > 0).sum()), issued=pred.size,
                            last_target=str(v[y > 0].max()), labels=exposure[key]["labels_sha256"],
                            max_abs=absolute, max_rel=relative,
                            forecasts={str(844+i): io.values_hash(a) for i, a in enumerate(pred)})
        if "Q" in m["block"]:
            hist.append((x, s, y))
            prior_end[task] = m["end"]
        else:
            require(len(hist) == (4 if task[0] == "full" else 12), "INCOMPLETE_HISTORY")
    ref.store(out / "FORECAST_LOCK.json", records)
    print("LOCK", len(records), "blocks", sum(r["issued"] for r in records.values()), "forecasts", flush=True)
    return packets


def run(out, replay=False):
    hashes, exposure, inputs, heads, lineage = preflight()
    out.mkdir(exist_ok=False)
    ref.store(out / "RUN_INTENT.json", dict(code=hashes, prior=PRIOR, config=CONFIG,
              counter_before=229949, planned=2160, scope="DEV_2015_2016_and_2015_2018"))
    try:
        packets = issue_all(out, exposure, inputs, heads, lineage)
        if replay:
            require(ref.digest(out / "FORECAST_LOCK.json") == ref.digest(OUT / "FORECAST_LOCK.json"),
                    "REPLAY_LOCK")
        report = score.evaluate(packets, OLD, out)
        files = {f.name: ref.digest(f) for f in out.iterdir()}
        ref.store(out / "RECEIPT.json", dict(**report, counter_before=229949, counter_after=232109,
                  outputs=files, final_admission=False, final_panels_read=0, completed=True))
        print("PASS", report)
    except BaseException as exc:
        ref.store(out / "STOP.json", {"error": repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.dev:
        run(OUT)
    else:
        require((OUT / "RECEIPT.json").exists(), "NEED_COMPLETED_RUN")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "repeat"
            run(path, replay=True)
            require({f.name: ref.digest(f) for f in path.iterdir()} ==
                    {f.name: ref.digest(f) for f in OUT.iterdir()}, "REPLAY_DIFF")
            print("BYTE REPLAY PASS")


if __name__ == "__main__":
    main()
