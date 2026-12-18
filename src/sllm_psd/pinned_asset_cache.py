"""Verified project-local assets shared read-only by serial experiment jobs."""
import hashlib
import json
from pathlib import Path
import re


def validate_plan(plan):
    if plan['schema_version'] != 1 or plan['max_total_bytes'] != 40 * 1024**3:
        raise ValueError('Unsupported asset budget')
    total = 0
    for alias, record in plan['assets'].items():
        if not re.fullmatch(r'[a-z0-9_]+', alias) or not re.fullmatch(r'[\w.-]+/[\w.-]+', record['repo']):
            raise ValueError('Unsafe asset alias/repository')
        if not re.fullmatch(r'[0-9a-f]{40}', record['revision']):
            raise ValueError('Need a full asset revision')
        if record['status'] != 'pinned_public_metadata_verified' or not record['files']:
            raise ValueError('Unreviewed asset identity')
        names = set()
        for f in record['files']:
            if Path(f['name']).name != f['name'] or f['name'] in names or f['size_bytes'] <= 0:
                raise ValueError('Unsafe/duplicate asset file')
            names.add(f['name'])
            expected = f.get('lfs_sha256') or f.get('git_blob_id')
            if not expected or not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', expected):
                raise ValueError('Missing asset digest')
            total += f['size_bytes']
        if record['result_kind'] == 'directory':
            if 'config.json' not in names or not any(n.endswith('.safetensors') for n in names):
                raise ValueError('Incomplete model snapshot')
        elif record['result_kind'] != 'refiner_file' or names != {'refiner_cotrain.pt'}:
            raise ValueError('Unknown asset result kind')
    if total != plan['total_declared_bytes'] or total > plan['max_total_bytes']:
        raise ValueError('Asset byte budget mismatch/exceeded')
    return total


def verify_file(path, spec):
    path = Path(path)
    size = path.stat().st_size
    if size != spec['size_bytes']:
        raise ValueError('Asset size mismatch: ' + spec['name'])
    algorithm = 'sha256' if spec.get('lfs_sha256') else 'sha1'
    digest = hashlib.new(algorithm)
    if algorithm == 'sha1':
        digest.update(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024): digest.update(block)
    expected = spec.get('lfs_sha256') or spec.get('git_blob_id')
    if digest.hexdigest() != expected:
        raise ValueError('Asset digest mismatch: ' + spec['name'])
    return dict(name=spec['name'], size_bytes=size, algorithm=algorithm, digest=expected)


def verify_ready(cache_root, plan_path):
    cache_root = Path(cache_root).resolve()
    plan_raw = Path(plan_path).read_bytes(); plan = json.loads(plan_raw)
    validate_plan(plan)
    ready = json.loads((cache_root / 'ready.json').read_text())
    if ready['plan_sha256'] != hashlib.sha256(plan_raw).hexdigest() or set(ready['paths']) != set(plan['assets']):
        raise ValueError('Ready asset receipt differs from frozen plan')
    checked = {}
    for alias, record in plan['assets'].items():
        path = Path(ready['paths'][alias]).resolve()
        if not path.is_relative_to(cache_root):
            raise ValueError('Asset path escapes project cache')
        checked[alias] = []
        for f in record['files']:
            file = path / f['name'] if record['result_kind'] == 'directory' else path
            if not file.resolve().is_relative_to(cache_root): raise ValueError('Asset file escapes cache')
            checked[alias].append(verify_file(file, f))
    return ready['paths'], checked


def acquire(cache_root, plan_path, journal_path):
    """Explicit registered acquisition; never invoked by normal inference."""
    from huggingface_hub import hf_hub_download
    cache_root = Path(cache_root).resolve(); cache_root.mkdir(parents=True, exist_ok=True)
    plan_raw = Path(plan_path).read_bytes(); plan = json.loads(plan_raw); validate_plan(plan)
    if (cache_root / 'ready.json').exists():
        return verify_ready(cache_root, plan_path)
    lock = cache_root / 'acquire-lock'; lock.mkdir(exist_ok=False)
    paths, checks = {}, {}
    try:
        with Path(journal_path).open('x', encoding='utf-8') as journal:
            for alias, record in plan['assets'].items():
                files = []
                for spec in record['files']:
                    path = Path(hf_hub_download(repo_id=record['repo'], revision=record['revision'],
                        filename=spec['name'], cache_dir=str(cache_root / 'hub'), token=False))
                    if not path.resolve().is_relative_to(cache_root):
                        raise ValueError('HF asset path escaped explicit cache')
                    verified = verify_file(path, spec)
                    files.append(path)
                    journal.write(json.dumps(dict(component=alias, repo=record['repo'], revision=record['revision'],
                        path=str(path), verified=verified)) + '\n'); journal.flush()
                if record['result_kind'] == 'directory' and len({p.parent for p in files}) != 1:
                    raise ValueError('Model files do not share one snapshot')
                paths[alias] = str(files[0].parent if record['result_kind'] == 'directory' else files[0])
                checks[alias] = [verify_file(p, spec) for p,spec in zip(files, record['files'])]
            ready = dict(plan_sha256=hashlib.sha256(plan_raw).hexdigest(), paths=paths, checked=checks,
                         scope='Pinned bytes ready; no loading, compatibility or performance conclusion')
            temporary = cache_root / 'ready.partial.json'
            with temporary.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps(ready, indent=2) + '\n')
            # The lock serializes writers; a final receipt is never overwritten.
            if (cache_root / 'ready.json').exists(): raise FileExistsError('Ready receipt already exists')
            temporary.rename(cache_root / 'ready.json')
        return paths, checks
    finally:
        lock.rmdir()
