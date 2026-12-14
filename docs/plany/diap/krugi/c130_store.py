"""Declared shared lifecycle serializer: exact scientific IDs, hex path names."""
import traceback
import uuid
from archive_prefix_r import PrefixViews
from c104_artifacts import RunStore as GenericStore, durable_json, file_sha


def path_component(name):
    if not isinstance(name, str) or not name.startswith('C130:'):
        raise ValueError('C130 scientific ID required for callback path')
    return 'id_'+name.encode('utf-8').hex()


class RunStore(PrefixViews,GenericStore):
    def evaluate(self, name, strategy, callback, scorer=None, on_start=None):
        attempt = uuid.uuid4().hex
        component = path_component(name)
        folder = self.root/(component+'_'+attempt)
        folder.mkdir(exist_ok=False)
        start = self.log('START', name=name, strategy=strategy, attempt_id=attempt)
        self.current_start = start
        durable_json(folder/'START.json', start)
        try:
            if on_start is not None:
                on_start(start)
            result = callback()
            views = self.save_views(folder, result)
            scores = {} if scorer is None else scorer(result)
            for view in views:
                views[view]['metrics'] = scores.get(view, {})
            manifest = dict(name=name, path_component=component, strategy=strategy,
                attempt_id=attempt, run_id=self.run_id, provenance_sha256=self.provenance_sha,
                views=views, metadata=result.get('metadata', {}))
            durable_json(folder/'manifest.json', manifest)
            self.log('SUCCESS', name=name, strategy=strategy, attempt_id=attempt,
                manifest=str((folder/'manifest.json').relative_to(self.root)),
                manifest_sha256=file_sha(folder/'manifest.json'))
            return manifest
        except BaseException as error:
            status = 'INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'ERROR'
            files = {str(p.relative_to(self.root)): file_sha(p)
                     for p in sorted(folder.rglob('*')) if p.is_file()}
            failure = self.log(status, name=name, strategy=strategy, attempt_id=attempt,
                exception=type(error).__name__, message=str(error), files=files,
                failure_manifest=str((folder/'failure.json').relative_to(self.root)),
                trace=traceback.format_exc())
            durable_json(folder/'failure.json', failure)
            raise
