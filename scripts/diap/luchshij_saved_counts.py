"""Copy saved N/DSR claims only; never import a backtest or calculate DSR."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


VERSION = "luchshij_saved_counts_v1"
TOKEN = "LUCHSHIJ_SAVED_COUNTS_ROOT_GO"
DSR_TITLE = "DSR при N попыток (разр. — разработка, пров. — проверка)"
COLUMNS = "показатель          S5 кр.8    S6 кр.8    S5 отб.    S6 отб."
LABELS = ("DSR разр.", "DSR пров. N откр", "DSR пров. N всех",
          "N разр.=попыток", "N откр.+соседи", "N попыт.+откр.")
ATTEMPTS = "Просмотров вне реестра:"
BEGIN = "<!-- SAVED_COUNTS_V1_BEGIN -->\n"
END = "<!-- SAVED_COUNTS_V1_END -->\n"
PREFIX = "## N/DSR: снимок сохранённого отчёта\n\n"
EXPLAIN = ("Скопировано из cel/otchet.md без пересчёта DSR.\n"
           "N — снимок учёта, включая консервативные повторы;\n"
           "он не означает число новых независимых гипотез.\n"
           "Правила, метрики и устойчивость пары не пересчитаны.\n\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(lines, prefix):
    found = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    require(len(found) == 1, f"nonunique/missing anchor: {prefix}")
    return found[0]


def decode(data):
    text = data.decode("utf-8")
    require("\r" not in text, "only LF UTF-8 documents supported")
    return text


def source_claims(data):
    lines = decode(data).splitlines(keepends=True)
    i = unique(lines, DSR_TITLE)
    require(i + 8 <= len(lines), "incomplete DSR block")
    require(lines[i] == DSR_TITLE + "\n", "unknown DSR title")
    require(lines[i + 1] == COLUMNS + "\n", "unknown four-column header")
    values = {}
    for k, label in enumerate(LABELS):
        number = r"\d+,\d{2}" if k < 3 else r"\d+"
        pattern = re.escape(label) + r" +(" + number + r")"
        pattern += (r" +(" + number + r")") * 3 + r"\n"
        match = re.fullmatch(pattern, lines[i + 2 + k])
        require(match is not None, f"unknown/missing four-column row: {label}")
        require(sum(x.startswith(label + " ") for x in lines) == 1,
                f"duplicated row: {label}")
        values[label] = match.groups()
    j = unique(lines, ATTEMPTS)
    require(j + 4 <= len(lines), "incomplete attempts block")
    patterns = (
        r"Просмотров вне реестра: S5 \d+, S6 \d+ \(всего \d+\)\n",
        re.escape("Попыток (варианты этапа «Ц» в реестре, без повторов):\n"),
        r"  S5: этап «Ц» \d+; до этапа «Ц» \d+; просмотры \d+ = \d+\n",
        r"  S6: этап «Ц» \d+; до этапа «Ц» \d+; просмотры \d+ = \d+\n")
    for k, pattern in enumerate(patterns):
        require(re.fullmatch(pattern, lines[j + k]) is not None,
                "unknown/missing attempts row")
    return {"values": values, "dsr": "".join(lines[i:i + 8]),
            "attempts": "".join(lines[j:j + 4])}


def section(claims):
    return (BEGIN + PREFIX + EXPLAIN + "```\n" + claims["attempts"]
            + claims["dsr"] + "```\n" + END + "\n")


def inline_edits(text, claims):
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode("utf-8")))
    starts = [unique(lines, "## S5: вариант хэш"),
              unique(lines, "## S6: вариант хэш")]
    found = [i for i, line in enumerate(lines) if line.startswith("DSR разр.:")]
    require(len(found) == 2, "expected exactly two inline DSR claims")
    edits = []
    for k, i in enumerate(found):
        require(starts[k] < i < (starts[1] if k == 0 else len(lines)),
                "inline DSR belongs to wrong strategy section")
        require(re.fullmatch(r"DSR разр\.: \d+,\d{2} \(N = \d+\); "
                             r"DSR пров\.: \d+,\d{2} \(N = \d+\)\n",
                             lines[i]) is not None, "unknown inline DSR field")
        v = claims["values"]
        replacement = (f"DSR разр.: {v[LABELS[0]][k + 2]} "
                       f"(N = {v[LABELS[3]][k + 2]}); DSR пров.: "
                       f"{v[LABELS[1]][k + 2]} (N = {v[LABELS[4]][k + 2]})\n")
        edits.append({"anchor": f"S{k + 5}_inline_dsr",
                      "start": offsets[i], "end": offsets[i + 1],
                      "old": lines[i], "new": replacement})
    return edits, offsets[starts[0]]


def declared_edits(source, packet):
    claims, text = source_claims(source), decode(packet)
    edits, insertion = inline_edits(text, claims)
    require(text.count(BEGIN) == text.count(END) <= 1,
            "missing/duplicated saved-counts markers")
    if BEGIN in text:
        a = text.index(BEGIN)
        z = text.index(END, a) + len(END) + 1
        old = text[a:z]
        prior = source_claims(old.encode("utf-8"))
        require(old == section(prior), "unknown content inside owned section")
        start = len(text[:a].encode("utf-8"))
        finish = len(text[:z].encode("utf-8"))
    else:
        require("SAVED_COUNTS_V1" not in text, "malformed owned marker")
        start = finish = insertion
        old = ""
    edits.append({"anchor": "four_column_saved_counts", "start": start,
                  "end": finish, "old": old, "new": section(claims)})
    return sorted(edits, key=lambda x: x["start"])


def render(packet, edits):
    parts, proof, cursor = [], [], 0
    for edit in edits:
        a, b = edit["start"], edit["end"]
        require(cursor <= a <= b <= len(packet), "overlapping edit")
        require(packet[a:b] == edit["old"].encode("utf-8"), "old bytes differ")
        unchanged = packet[cursor:a]
        proof.append({"start": cursor, "end": a, "size": len(unchanged),
                      "sha256": sha(unchanged)})
        parts.extend((unchanged, edit["new"].encode("utf-8")))
        cursor = b
    tail = packet[cursor:]
    proof.append({"start": cursor, "end": len(packet), "size": len(tail),
                  "sha256": sha(tail)})
    parts.append(tail)
    return b"".join(parts), proof


def build_plan(source, packet):
    edits = declared_edits(source, packet)
    result, proof = render(packet, edits)
    return {"version": VERSION, "source_sha256": sha(source),
            "packet_sha256": sha(packet), "result_sha256": sha(result),
            "edits": edits, "unchanged_segments": proof,
            "unchanged_bytes": sum(x["size"] for x in proof)}


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n").encode("utf-8")


def verified_plan(plan, source, packet):
    expected = build_plan(source, packet)
    require(set(plan) == set(expected) | {"source", "packet"}, "unknown plan keys")
    require({k: plan[k] for k in expected} == expected, "plan/hash/proof differs")
    return render(packet, expected["edits"])[0]


def read_plan(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs)


def exclusive(path, data):
    with Path(path).open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def current(plan, old=True):
    source = Path(plan["source"]).read_bytes()
    packet = Path(plan["packet"]).read_bytes()
    require(sha(source) == plan["source_sha256"], "source changed")
    wanted = plan["packet_sha256"] if old else plan["result_sha256"]
    require(sha(packet) == wanted, "packet changed")
    return source, packet


def plan_files(source, packet):
    source, packet = Path(source).resolve(), Path(packet).resolve()
    require(source != packet, "source and packet must differ")
    plan = build_plan(source.read_bytes(), packet.read_bytes())
    return dict(plan, source=str(source), packet=str(packet))


def apply(plan, out, parent_go):
    require(parent_go == TOKEN, "explicit root GO required")
    out = Path(out).resolve()
    require(out.is_dir() and not any(out.iterdir()), "OUT must exist and be empty")
    source, packet = current(plan)
    result = verified_plan(plan, source, packet)
    target = Path(plan["packet"])
    require(not target.is_symlink(), "symlink packet refused")
    lock = target.with_name(target.name + ".saved_counts.lock")
    exclusive(lock, canonical({"pid": os.getpid(), "plan_sha256": sha(canonical(plan))}))
    temporary = None
    try:
        for name, data in (("source.md", source), ("original.md", packet),
                           ("result.md", result), ("plan.json", canonical(plan))):
            exclusive(out / name, data)
        fsync_directory(out)
        current(plan)
        descriptor, temporary = tempfile.mkstemp(prefix=".saved_counts_", dir=target.parent)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(result)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, target.stat().st_mode & 0o777)
        current(plan)
        os.replace(temporary, target)
        temporary = None
        fsync_directory(target.parent)
        finish = {"version": VERSION, "status": "APPLIED",
                  "files": {p.name: sha(p.read_bytes()) for p in sorted(out.iterdir())}}
        exclusive(out / "completion.json", canonical(finish))
        fsync_directory(out)
    finally:
        if temporary is not None:
            os.unlink(temporary)
        lock.unlink()
    return check(out)


def check(out):
    out = Path(out)
    names = {"source.md", "original.md", "result.md", "plan.json", "completion.json"}
    require({p.name for p in out.iterdir()} == names, "incomplete/unknown artifact inventory")
    finish = read_plan(out / "completion.json")
    require(set(finish) == {"version", "status", "files"}, "unknown completion keys")
    require(finish["version"] == VERSION and finish["status"] == "APPLIED", "not applied")
    require(set(finish["files"]) == names - {"completion.json"}, "incomplete hashes")
    for name, digest in finish["files"].items():
        require(sha((out / name).read_bytes()) == digest, f"artifact changed: {name}")
    plan = read_plan(out / "plan.json")
    source, packet = (out / "source.md").read_bytes(), (out / "original.md").read_bytes()
    expected = verified_plan(plan, source, packet)
    require((out / "result.md").read_bytes() == expected, "result differs from exact mapping")
    current(plan, old=False)
    return {"status": "PASS", "source_sha256": sha(source),
            "packet_sha256": sha(expected), "unchanged_bytes": plan["unchanged_bytes"],
            "edits": len(plan["edits"]), "history_calls": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--source", required=True)
    p.add_argument("--packet", required=True)
    p.add_argument("--plan", required=True, help="new plan JSON; never overwrite")
    for name in ("verify", "apply"):
        p = commands.add_parser(name)
        p.add_argument("--plan", required=True)
        if name == "apply":
            p.add_argument("--out", required=True, help="existing empty archive directory")
            p.add_argument("--parent-go", required=True)
    commands.add_parser("check").add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = plan_files(args.source, args.packet)
        exclusive(args.plan, canonical(result))
    elif args.command == "check":
        result = check(args.out)
    else:
        plan = read_plan(args.plan)
        if args.command == "apply":
            result = apply(plan, args.out, args.parent_go)
        else:
            source, packet = current(plan)
            verified_plan(plan, source, packet)
            result = {"status": "PASS", "history_calls": 0, "changed": False}
    print(canonical(result).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
