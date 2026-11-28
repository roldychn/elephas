"""Build only from a clean, committed checkout; then audit every distribution."""
import hashlib
import subprocess
import sys
import tomllib
from pathlib import Path

from check_release import check

root = Path(__file__).resolve().parents[1]
version = tomllib.loads((root / 'pyproject.toml').read_text())['project']['version']
if subprocess.check_output(['git', 'status', '--porcelain'], cwd=root).strip():
    raise SystemExit('Commit source changes before building release artifacts.')
dist = root / 'dist'
if dist.exists() and any(dist.iterdir()):
    raise SystemExit('Use an empty dist directory; stale artifacts are not accepted.')
dist.mkdir(exist_ok=True)
subprocess.run([sys.executable, '-m', 'build', '--outdir', str(dist)], cwd=root, check=True)
subprocess.run(['git', 'archive', '--format=zip', f'--prefix=elephas-{version}/',
                '-o', str(dist / f'elephas-{version}.zip'), 'HEAD'], cwd=root, check=True)
files = sorted(p for p in dist.iterdir() if p.is_file())
(dist / 'SHA256SUMS').write_text(''.join(
    f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in files))
check(dist)
