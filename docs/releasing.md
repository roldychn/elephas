# Release procedure

A rename is complete only when the public release and its installed downloads
agree. Updating main or the repository name does not update old tags or assets.

1. Update `pyproject.toml`, run `uv lock`, and write versioned notes under
   `docs/releases/`. Keep historical benchmark versions intact. Update the
   README download link and any upgrade guidance.
2. Commit the intended source. From that clean checkout, build with
   `uv run --with build python scripts/build_release.py` (requires an empty
   `dist/`). The script builds a wheel from the sdist, creates the source ZIP
   from the commit, generates `SHA256SUMS`, and audits all three distributions.
3. Install the wheel, sdist and extracted ZIP into separate fresh environments.
   Run from outside the checkout: `elephas --help`, `elephas doctor --json`,
   the CPU tests and `examples/agent_memory.py`. Verify imports resolve inside
   each environment, not to the development checkout. GPU claims require
   separate hardware evidence; do not relabel historical timings.
4. Push the tested commit and wait for the required CI checks. Tag that exact
   commit. Create a draft release with the verified title, notes and all four
   assets. Do not retag an already published version or silently replace its
   historical package contents.
5. Download the assets from the draft into a new directory, compare SHA-256
   hashes, and run `scripts/check_release.py DOWNLOADED_DIR --release-json
   RELEASE_JSON`. `RELEASE_JSON` is the GitHub REST release response and checks
   the title, tag, body and asset list. Confirm the tag resolves to the tested
   commit before publishing.
6. Publish, mark the new version latest, then read back the public release and
   download its assets again. Re-run the audit and install the downloaded wheel
   for the CLI/MCP smoke test. Check the release page's title, version, links and
   filenames. Only then report completion.

CI's `release-package` job performs the build/artifact audit and tests a wheel
installed outside the checkout. The release operator still checks the actual
GitHub release surface and the downloadable bytes.
