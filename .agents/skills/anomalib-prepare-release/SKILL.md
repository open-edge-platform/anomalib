---
name: anomalib-prepare-release
description: >-
  Prepares an Anomalib library release PR by generating the versioned CHANGELOG.md section with git-cliff, bumping
  [project].version in pyproject.toml, refreshing root and Studio uv.lock files, updating CITATION.cff, polishing
  release notes, and validating release-note extraction. Use when asked to prepare a release, cut a new version, or
  generate release notes for Anomalib. Do not use for regular feature/bugfix PRs (which should not edit CHANGELOG.md).
license: Apache-2.0
---

# Prepare an Anomalib Library Release

Use this skill to prepare a reviewable `chore/release/v<X.Y.Z>` pull request against `main` using the repository's
deterministic release tooling (`git-cliff` configured in `pyproject.toml`, `.github/scripts/changelog.py`, and `uv`).

> Note: `.github/workflows/prepare-release.yaml` runs the same deterministic commands as a zero-setup GitHub Actions
> fallback (including `dry_run` previews). Use this skill when preparing and polishing a release PR with an agent.

## 1. Pre-flight checks

Before making any edits, confirm the target release version `VERSION` (bare semver `X.Y.Z`, e.g., `2.8.1`):

1. Ensure `VERSION` matches `^[0-9]+\.[0-9]+\.[0-9]+$` (no `-rc` suffix; `.github/workflows/release-lib.yaml` only
   publishes stable `lib/vX.Y.Z` tags).
2. Fetch `origin` and base the release branch on `origin/main`:

   ```bash
   git fetch origin main --tags
   git checkout -b "chore/release/v${VERSION}" origin/main
   ```

3. Verify the target tag does not already exist (never overwrite a published release):

   ```bash
   if git rev-parse -q --verify "refs/tags/lib/v${VERSION}" >/dev/null; then
     echo "Error: tag lib/v${VERSION} already exists." >&2
     exit 1
   fi
   ```

## 2. Generate changelog and bump version + lockfiles

Always generate the initial section with `git-cliff` rather than hand-authoring PR links or attributions from memory
(with `GITHUB_TOKEN` set in the environment for GitHub `@author` lookup, or `--offline` if working offline):

```bash
# Use --unreleased by default, or pass "-- <since_tag>..HEAD" for an explicit range.
uvx git-cliff==2.14.2 --unreleased --tag "lib/v${VERSION}" \
  | python3 .github/scripts/changelog.py update \
      --version "${VERSION}" \
      --changelog CHANGELOG.md

uv version "${VERSION}" --no-sync
uv lock --directory application/backend
```

`changelog.py update` migrates any existing curated `## [Unreleased]` entries into the new version section,
deduplicates generated entries by PR URL, and resets `## [Unreleased]` to the auto-generated placeholder.

## 3. Polish release notes and metadata

Review the generated `## [v<X.Y.Z>]` section in `CHANGELOG.md` and improve readability without inventing metadata:

- Group repetitive Renovate dependency or GitHub Actions updates into concise bullets when helpful, keeping every
  referenced PR URL and `@author` accurate.
- Clarify vague commit titles using actual PR/commit details, and add or refine breaking-change migration notes when
  needed (fenced code blocks and multi-paragraph migration notes are preserved verbatim by `changelog.py extract`).
- Keep neighboring bullets contiguous under existing Keep a Changelog headings (`Added`, `Removed`, `Changed`,
  `Deprecated`, `Fixed`) with each entry containing its change-type emoji, bold scope, summary, `@author`, and PR URL.
- Update `CITATION.cff` (`version` and `date-released`) to match `VERSION` and the release date (`YYYY-MM-DD`).

## 4. Validate before committing

Run all release validation gates:

```bash
# Confirm GitHub Release notes extract cleanly and match the intended section verbatim.
python3 .github/scripts/changelog.py extract \
  --version "lib/v${VERSION}" \
  --changelog CHANGELOG.md

# Confirm both lockfiles match pyproject.toml.
uv lock --check
uv lock --check --directory application/backend

# Run repo linters/hooks on modified files.
uv run prek run --files pyproject.toml CHANGELOG.md CITATION.cff
```

## 5. Commit and open the release PR

1. Stage only the release preparation files and commit with DCO sign-off:

   ```bash
   git add pyproject.toml uv.lock application/backend/uv.lock CHANGELOG.md CITATION.cff
   git commit -s -m "chore(release): prepare v${VERSION}"
   ```

2. Push `chore/release/v${VERSION}` and open a PR targeting `main` titled `chore(release): prepare v${VERSION}`.
3. Do **not** create or push the `lib/v${VERSION}` git tag automatically unless the user explicitly asks; after the PR
   is reviewed and merged to `main`, pushing `lib/v${VERSION}` triggers `.github/workflows/release-lib.yaml` to build,
   publish to PyPI, and create the GitHub Release using the exact extracted `CHANGELOG.md` section.
