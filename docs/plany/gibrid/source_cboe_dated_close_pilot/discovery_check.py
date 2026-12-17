"""Local documentary proof only; never opens source CSV or quote fields."""
from pathlib import Path
from hashlib import sha256
import json
HERE=Path(__file__).resolve().parent


def verify_local():
    info=json.loads((HERE/'DISCOVERY.json').read_text())
    artifacts={r['series']:r['url'] for r in info['artifacts']}
    for key,file,series in (('historical_page','history.html','VIX'),('index_page','vix3m_index.html','VIX3M')):
        data=(HERE/'local_docs'/file).read_bytes();record=info[key]
        assert len(data)==record['bytes'] and sha256(data).hexdigest()==record['sha256']
        assert artifacts[series].encode() in data
        if series=='VIX3M':
            sentence='On September 18, 2017 the ticker symbol for the Cboe Three-Month Volatility Index was changed from “VXV” to “VIX3M”)'
            assert sentence.encode() in data
    return dict(passed=True,documentary_metadata_only=True,local_document_bodies_SHA_verified=True,
        official_artifact_links_verified=True,ticker_bridge_date='2017-09-18',
        dataset_HTTP_requests=0,quote_fields_decoded=False,CSV_header_verified=False,
        source_model_admission=False,predictor_admission=False)


if __name__=='__main__':print(json.dumps(verify_local(),indent=2))
