"""Verify an unpacked artifact's content manifest without changing files."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
if __name__=='__main__':
    manifest=json.loads((ROOT/'SHA256_MANIFEST.json').read_text(encoding='utf-8'))
    for name,row in manifest.items():
        p=ROOT/name
        assert p.is_file() and p.stat().st_size==row['bytes'], 'Size or missing file: '+name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'], 'Hash mismatch: '+name
    print(json.dumps({'passed':True,'verified_entries':len(manifest)}))
