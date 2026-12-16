from pathlib import Path
import json, hashlib, gzip
def sha(data):
    return hashlib.sha256(data).hexdigest()

base=Path("docs/plany/gibrid/g006/reserve/r22/history")
versions=[
    ("own_S_E2016_02","HISTORY_CODE_02.json","343b1e4b9cc99d5611f315cbb162f804e12e50190b7b070cc4317c8cbf7263b8"),
    ("optimized/own_S_E2016_04","optimized/HISTORY_E2016_CODE_04.json","003e1a22fbbb45e82579b8a02842bd5dd7b74a9e3139f23c9389d4db29823e06")]
results=[]
for name,code,checksum in versions:
    folder=base/name
    raw=(folder/'RUN_PROTOCOL.json').read_bytes()
    assert sha(raw)==checksum
    a=json.loads(raw)
    assert a['code_version']==sha((base/code).read_bytes())
    assert a['status']=='PASS_OWN_S_FROZEN' and not a['E_opened'] and a['branch']=='E2016'
    assert len(a['seal']['blocks'])==5
    contents={}
    for record in a['seal']['streams']:
        ident=(record['block'],record['kind'])
        assert record['branch']=='E2016' and ident not in contents
        p=folder/'{kind}_{branch}_{block}.jsonl.gz'.format(**record)
        payload=p.read_bytes()
        assert len(payload)==record['bytes'] and sha(payload)==record['sha256']
        data=gzip.decompress(payload)
        assert sha(data)==record['logical_sha256'] and len(data.splitlines())==record['rows']
        contents[ident]=(record['rows'],sha(data),sha(payload))
    print(name,len(contents),sum(row[0] for key,row in contents.items() if key[1]=='issuance'))
    assert len(contents)==24
    results.append(contents)
v,w=results
assert set(v)==set(w)
for key in sorted(v):
    assert v[key][0]==w[key][0]
    print(*key,v[key][0],int(v[key][1]==w[key][1]),int(v[key][2]==w[key][2]))
print('streams logical and physical',sum(v[k][1]==w[k][1] for k in v),sum(v[k][2]==w[k][2] for k in v))
