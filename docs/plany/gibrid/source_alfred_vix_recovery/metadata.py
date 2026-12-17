"""Same typed source API, strengthened with V2 seed/resolution provenance."""
from ..source_alfred_vix_dense.metadata import MetadataArchive as OriginalMetadataArchive
from .ledger import RecoveryLedger

class MetadataArchive(OriginalMetadataArchive):
    def __init__(self,root,rows=None,plan=None):
        super().__init__(root,rows=rows)
        self.ledger=RecoveryLedger(root,plan=plan)
