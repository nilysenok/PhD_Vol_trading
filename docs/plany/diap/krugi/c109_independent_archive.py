"""Durable immutable code/fact/selected-source snapshots after guarded bounded ETL."""
import os
import pandas as pd
import c104_artifacts as artifacts
from c109_independent_proof import ROOT


def archive(store,inputs,authorization):
    folder=store.root/'source_archive';folder.mkdir();records={}
    expected=dict(inputs['code_sha256'],**inputs['contract_sha256'])
    for relative,digest in sorted(expected.items()):
        path=artifacts.within(ROOT,relative)
        if artifacts.file_sha(path)!=digest:
            raise ValueError('frozen source changed before archive')
        destination=folder/('code_'+str(len(records))+path.suffix)
        with destination.open('xb') as stream:
            stream.write(path.read_bytes());stream.flush();os.fsync(stream.fileno())
        records[relative]=dict(path=str(destination.relative_to(store.root)),sha256=artifacts.file_sha(destination))
    destination=folder/'synthetic_proof.json';artifacts.durable_json(destination,authorization)
    records['synthetic_proof']=dict(path=str(destination.relative_to(store.root)),sha256=artifacts.file_sha(destination))
    store.log('SOURCE_SNAPSHOTS',name='source',artifacts=records)
