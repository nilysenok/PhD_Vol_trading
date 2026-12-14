"""Read covers only for ambiguous slots, retaining no body text."""
import csv
from pathlib import Path
import audit
from summarize import rows


def main():
    checks=rows("context_check.csv")
    assert len(checks)==72 and all(r["sha_match"]=="1" for r in checks)
    for r in rows("documents.csv"):
        if r["state"]!="uncertain_title":
            continue
        assert r["source"] in audit.names(r["slot"])
        audit.time.sleep(.7)
        response=audit.requests.get(r["source"],allow_redirects=False,timeout=25)
        assert response.status_code==200
        assert audit.hashlib.sha256(response.content).hexdigest()==r["sha256"]
        with audit.pymupdf.open(stream=response.content,filetype="pdf") as doc:
            t=audit.norm(doc[0].get_text())
            print(r["slot"],audit.re.sub(r"\d+", "",t[:160]))


if __name__=="__main__":
    main()
