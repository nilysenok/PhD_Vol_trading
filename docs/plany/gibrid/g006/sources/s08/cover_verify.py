"""Cross-check geometric classifications and records without network access."""
from collections import Counter
import audit
from summarize import rows


def main():
    src={r["slot"]:r for r in rows("documents.csv")}
    out=rows("cover_results.csv")
    logs=rows("cover_requests.csv")
    windows={r["slot"]:r for r in rows("windows.csv")+rows("seasonal_windows.csv")}
    assert len(out)==len(src)==72 and [r["slot"] for r in out]==list(src)
    assert all(r["url"]==src[r["slot"]]["source"] for r in logs)
    for r in out:
        k=r["slot"]
        if r["state"] not in ("changed","unchanged"):
            print(k,r["state"])
            continue
        assert any(l["http"]=="200" and l["slot"]==k for l in logs)
        assert r["sha256"]==src[k]["sha256"]
        assert r["title"]==r["top_hits"].split("|")[0]
        assert r["month"]=="1" and float(r["first_y"])<.5
        yy=[float(x) for x in r["later_y"].split("|") if x]
        assert len(yy)==int(r["later_standard"])
        assert sum(x>=.5 for x in yy)==int(r["lower_standard"])
        assert all(y>=float(r["first_y"]) for y in yy)
        assert (r["state"]=="changed")== (r["prior"]!=r["title"])
        if r["state"]=="changed":
            print(k,r["prior"],r["title"],r["pages"],r["end"],r["match"])
            assert r["match"]=="1" and r["end"]==windows[k]["window_end"]
    checked={r["slot"]:r for r in rows("documents.csv")+rows("seasonal_documents.csv")}
    assert all(r["sha256"]==src[r["slot"]]["sha256"] for r in out)
    print("confirmed pages",sum(int(checked[r["slot"]]["pages"]) for r in out if r["title"]!="unknown"))
    print("counts",Counter(r["title"] for r in out))
    print("later",Counter(r["later_standard"] for r in out))
    print("lower",Counter(r["lower_standard"] for r in out))
    print("seasonal",[r["slot"] for r in out if r["title"] in ("summer","winter")])


if __name__=="__main__":
    main()
