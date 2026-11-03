#!/usr/bin/env python
"""Register or verify the existing weekly pilot without connecting to a broker."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_platform.core.execution.paper.ibkr.forward import freeze, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze', 'verify'])
    parser.add_argument('--profile', choices=['etf', 'equity'], default='etf')
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args(argv)
    path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    spec = freeze(ROOT, path, args.profile) if args.command == 'freeze' else verify(ROOT, path)
    print(json.dumps({k: spec[k] for k in ['freeze_id', 'registered_at_utc', 'profile']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
