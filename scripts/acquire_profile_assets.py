"""Acquire registered pinned files into this project's immutable inference cache."""
import argparse
import json
from pathlib import Path

from sllm_psd.pinned_asset_cache import acquire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.cache_root.resolve().is_relative_to((args.project / 'cache/pinned-assets').resolve()):
        raise ValueError('Only the explicitly registered project asset cache is allowed')
    if args.output.exists(): raise FileExistsError('Preserve acquisition provenance')
    paths, checks = acquire(args.cache_root, args.plan, args.output.with_suffix('.jsonl'))
    args.output.write_text(json.dumps(dict(paths=paths, checks=checks), indent=2) + '\n')
    print(json.dumps(dict(assets=len(paths), actual_bytes_verified=True)))


if __name__ == '__main__': main()
