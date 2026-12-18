"""Verify the names, versions, contents and hashes of the actual release files."""
import argparse
import configparser
import hashlib
import json
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(directory, release_json=None):
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    version = project['version']
    require(project['name'] == 'elephas-mcp', 'Unexpected project name')
    require(project['scripts'] == {'elephas': 'elephas.cli:main', 'elephas-mcp': 'elephas.cli:main_mcp'}, 'Unexpected CLI entry point')
    files = [f'elephas-{version}.zip', f'elephas_mcp-{version}.tar.gz',
             f'elephas_mcp-{version}-py3-none-any.whl']
    actual = {p.name for p in directory.iterdir() if p.is_file() and not p.name.startswith('.')}
    require(actual == {*files, 'SHA256SUMS'}, f'Unexpected/missing artifacts: {actual}')
    sums = {}
    for line in (directory / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        require(name not in sums, f'Duplicate checksum: {name}')
        sums[name] = digest
    require(set(sums) == set(files), 'Checksum manifest must cover exactly the three artifacts')
    for name in files:
        require(hashlib.sha256((directory / name).read_bytes()).hexdigest() == sums[name],
                f'Checksum mismatch: {name}')

    with zipfile.ZipFile(directory / files[2]) as wheel:
        names = wheel.namelist()
        require(not any('fieldnote' in n.lower() for n in names), 'Legacy package in wheel')
        prefix = f'elephas_mcp-{version}.dist-info/'
        meta = BytesParser().parsebytes(wheel.read(prefix + 'METADATA'))
        require(meta['Name'] == 'elephas-mcp' and meta['Version'] == version,
                'Wheel metadata name/version mismatch')
        entry = configparser.ConfigParser()
        entry.read_string(wheel.read(prefix + 'entry_points.txt').decode())
        require(dict(entry['console_scripts']) == {'elephas': 'elephas.cli:main', 'elephas-mcp': 'elephas.cli:main_mcp'},
                'Wheel CLI entry point mismatch')
        for required in ('elephas/cli.py', 'elephas/agent.py', 'elephas/rescue.py', 'elephas/qualifiers.py',
                         'elephas/capture.py', 'elephas/corrections.py',
                         'elephas/scope_checks.py', 'elephas/spark.py', 'elephas/preflight.py', 'elephas/guard.py',
                         'elephas/gpu/text_graphs.py', 'elephas/gpu/bench_graphs.py', 'elephas/web/index.html'):
            require(required in names, f'Wheel missing {required}')
        for name in names:
            if name.startswith('elephas/') and name.endswith(('.py', '.html', '.js', '.css')):
                require(b'fieldnote' not in wheel.read(name).lower(), f'Legacy name in {name}')
                require(wheel.read(name) == (ROOT / name).read_bytes(), f'Wheel differs: {name}')

    def source_check(read, names, prefix):
        require(not any('fieldnote' in n.lower() for n in names), 'Legacy source path')
        packaged = tomllib.loads(read(prefix + 'pyproject.toml').decode())['project']
        require(packaged == project, 'Source project metadata differs from checkout')
        for name in ('README.md', 'README.zh-CN.md', 'docs/agents.md', 'CONTRIBUTING.md',
                     'docs/corrections.md', 'tests/test_corrections.py', 'examples/review_claims.py',
                     'examples/check_meaning.py', 'docs/benchmarks/meaning-before.json',
                     'docs/benchmarks/meaning-after.json', 'examples/check_budget.py', 'examples/replay_compaction.py', 'scripts/build_replay.py',
                     'docs/try/index.html', 'docs/try/template.html', 'docs/try/replay.js', 'docs/try/style.css',
                     'docs/benchmarks/qwen-before.json', 'docs/benchmarks/qwen-after.json',
                     'docs/agents.zh-CN.md', 'docs/preflight-hooks.md', 'examples/agent_memory.py', 'uv.lock',
                     'scripts/check_release.py', 'scripts/build_release.py', 'scripts/summarize_graphs.py',
                     'docs/benchmarks/cuda-graphs-gb10.json', 'docs/benchmarks/cuda-graphs.md',
                     f'docs/releases/v{version}.md'):
            require(prefix + name in names, f'Source missing {name}')
            require(read(prefix + name) == (ROOT / name).read_bytes(),
                    f'Source differs from checkout: {name}')
        for name in names:
            relative = name.removeprefix(prefix)
            if name.startswith(prefix) and relative.startswith('elephas/'):
                require((ROOT / relative).is_file() and read(name) == (ROOT / relative).read_bytes(),
                        f'Packaged runtime differs: {relative}')

    with zipfile.ZipFile(directory / files[0]) as archive:
        source_check(archive.read, [n for n in archive.namelist() if not n.endswith('/')],
                     f'elephas-{version}/')
    with tarfile.open(directory / files[1]) as archive:
        source_check(lambda name: archive.extractfile(name).read(),
                     [m.name for m in archive.getmembers() if m.isfile()], f'elephas_mcp-{version}/')

    notes = (ROOT / f'docs/releases/v{version}.md').read_text()
    server_meta = json.loads((ROOT / 'server.json').read_text())
    require(server_meta['version'] == version, 'server.json version mismatch')
    require(server_meta['name'] == 'io.github.roldychn/elephas', 'Unexpected MCP server name')
    require(server_meta['packages'][0]['version'] == version, 'server.json package version mismatch')
    require('mcp-name: io.github.roldychn/elephas' in (ROOT / 'README.md').read_text(),
            'README.md missing PyPI MCP ownership marker')
    require('fieldnote' not in notes.lower(), 'New release notes contain a legacy identifier')
    for token in (f'v{version}', f'elephas-{version}.zip', 'elephas-mcp', 'elephas mcp'):
        require(token in notes, f'Release notes missing {token}')
    if release_json:
        remote = json.loads(release_json.read_text())
        require(remote['tag_name'] == f'v{version}', 'Release tag mismatch')
        require(remote['name'] == f'Elephas v{version} — local agent memory over MCP', 'Release title mismatch')
        require(remote['body'].strip() == notes.strip(), 'Published notes differ from verified notes')
        require({a['name'] for a in remote['assets']} == {*files, 'SHA256SUMS'},
                'Published asset names differ')
    print(f'PASS: Elephas v{version}: archive, wheel, sdist, CLI, notes and SHA256SUMS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--release-json', type=Path)
    args = parser.parse_args()
    check(args.directory, args.release_json)
