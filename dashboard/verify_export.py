"""Verify exported dashboard JSON without training or source dependencies."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent / 'public' / 'data'
manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
errors = []
def reject(value):
    raise ValueError('Non-finite JSON: ' + value)
for item in manifest['files']:
    try:
        data = (root / item['path']).read_bytes()
        json.loads(data, parse_constant=reject)
        if len(data) != item['bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('Manifest mismatch')
    except Exception as exc:
        errors.append(f"{item['path']}: {exc}")
if len(manifest['charts']) != 20:
    errors.append('Expected 20 chart entries')
print(f"Checked {len(manifest['files'])} files; {len(manifest['charts'])} charts")
for error in errors:
    print(error)
print('FAILED' if errors else 'PASSED')
raise SystemExit(bool(errors))
