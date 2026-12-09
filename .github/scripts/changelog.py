#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Insert git-cliff sections into CHANGELOG.md and extract release notes."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_VERSION_HEADING_RE = re.compile(r"^## \[(?P<label>[^\]]+)\](?:\s*-\s*(?P<date>.+))?$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
_PR_URL_RE = re.compile(r"https://github\.com/[^/\s]+/[^/\s]+/pull/(\d+)")
_CHANGELOG_SECTIONS = ("Added", "Removed", "Changed", "Deprecated", "Fixed")
_UNRELEASED_NOTE = "<!-- Release notes are auto-generated from Conventional Commit PR titles at release time. -->"


def _update_fence_state(line: str, active_fence: tuple[str, int] | None) -> tuple[str, int] | None:
    """Track CommonMark fenced code blocks (backticks or tildes)."""
    stripped = line.lstrip(" \t")
    if len(line) - len(stripped) > 3:
        return active_fence
    if active_fence is None:
        match = _FENCE_OPEN_RE.match(line)
        if match is None:
            return None
        fence = match.group("fence")
        if fence[0] == "`" and "`" in line[match.end() :]:
            return None
        return (fence[0], len(fence))
    fence_char, fence_len = active_fence
    closing = stripped.rstrip()
    if len(closing) >= fence_len and set(closing) == {fence_char}:
        return None
    return active_fence


def normalize_version(version: str) -> str:
    """Normalize a version or tag string like ``lib/v2.7.1`` or ``v2.7.1`` to ``2.7.1``."""
    cleaned = version.strip()
    if cleaned.startswith("lib/"):
        cleaned = cleaned[len("lib/") :]
    if cleaned.startswith("v"):
        cleaned = cleaned[1:]
    if not cleaned:
        msg = f"Invalid empty version string: {version!r}"
        raise ValueError(msg)
    return cleaned


def _trim_blank_lines(lines: list[str]) -> list[str]:
    """Return a copy of ``lines`` with leading and trailing blank lines removed."""
    trimmed = list(lines)
    while trimmed and not trimmed[0].strip():
        trimmed.pop(0)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    return trimmed


def _split_subsections(section_lines: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Split a release body into preamble lines and ``subsection -> body lines``."""
    preamble: list[str] = []
    subsections: dict[str, list[str]] = {}
    current_name: str | None = None
    active_fence: tuple[str, int] | None = None

    for line in section_lines:
        active_fence = _update_fence_state(line, active_fence)
        if active_fence is None and line.startswith("### "):
            current_name = line[4:].strip()
            subsections.setdefault(current_name, [])
            continue
        if current_name is None:
            preamble.append(line)
        else:
            subsections[current_name].append(line)

    cleaned_preamble = _trim_blank_lines([line for line in preamble if line.strip() != _UNRELEASED_NOTE])
    cleaned_subsections = {name: trimmed for name, body in subsections.items() if (trimmed := _trim_blank_lines(body))}
    return cleaned_preamble, cleaned_subsections


def _merge_curated_into_section(curated_lines: list[str], new_section_lines: list[str]) -> list[str]:
    """Merge curated Unreleased or existing release entries into ``new_section_lines``, deduped by PR URL."""
    curated_preamble, curated_subsections = _split_subsections(curated_lines)
    if (not curated_preamble and not curated_subsections) or not new_section_lines:
        return new_section_lines

    heading = new_section_lines[0]
    gen_preamble, gen_subsections = _split_subsections(new_section_lines[1:])

    curated_all_lines = [*curated_preamble, *(line for body in curated_subsections.values() for line in body)]
    curated_prs = {pr for line in curated_all_lines for pr in _PR_URL_RE.findall(line)}
    curated_exact = {line.strip() for line in curated_all_lines if line.strip()}

    def _filter_generated(lines: list[str]) -> list[str]:
        kept: list[str] = []
        active_fence: tuple[str, int] | None = None
        for line in lines:
            active_fence = _update_fence_state(line, active_fence)
            if active_fence is None:
                stripped = line.strip()
                if stripped in curated_exact:
                    continue
                if stripped.startswith("- ") and any(pr in curated_prs for pr in _PR_URL_RE.findall(line)):
                    continue
            kept.append(line)
        return _trim_blank_lines(kept)

    merged_preamble = [*curated_preamble, *_filter_generated(gen_preamble)]
    ordered_names: list[str] = [
        name for name in _CHANGELOG_SECTIONS if name in curated_subsections or name in gen_subsections
    ]
    for name in (*curated_subsections, *gen_subsections):
        if name not in ordered_names:
            ordered_names.append(name)

    merged: list[str] = [heading]
    if merged_preamble:
        merged.extend(["", *merged_preamble])
    for name in ordered_names:
        body = [*curated_subsections.get(name, []), *_filter_generated(gen_subsections.get(name, []))]
        if body:
            merged.extend(["", f"### {name}", "", *body])
    return merged


def update_changelog_content(existing: str, version: str, new_section: str) -> str:
    """Insert or replace ``## [v<version>]`` in ``CHANGELOG.md`` content."""
    bare_version = normalize_version(version)
    lines = existing.splitlines()
    new_section_lines = new_section.strip("\n").splitlines()

    target_start: int | None = None
    target_end = len(lines)
    first_release_idx: int | None = None
    unreleased_idx: int | None = None
    active_fence: tuple[str, int] | None = None

    for idx, line in enumerate(lines):
        active_fence = _update_fence_state(line, active_fence)
        if active_fence is not None:
            continue
        match = _VERSION_HEADING_RE.match(line)
        if match is None:
            continue
        if target_start is not None:
            target_end = idx
            break
        label = match.group("label").strip()
        if label.lower() == "unreleased":
            unreleased_idx = idx
            continue
        if first_release_idx is None:
            first_release_idx = idx
        if normalize_version(label) == bare_version:
            target_start = idx

    if target_start is not None:
        new_section_lines = _merge_curated_into_section(lines[target_start + 1 : target_end], new_section_lines)
        tail = lines[target_end:]
        while tail and not tail[0].strip():
            tail.pop(0)
        if tail:
            updated_lines = [*lines[:target_start], *new_section_lines, "", *tail]
        else:
            updated_lines = [*lines[:target_start], *new_section_lines]
    elif first_release_idx is not None:
        if unreleased_idx is not None:
            new_section_lines = _merge_curated_into_section(
                lines[unreleased_idx + 1 : first_release_idx],
                new_section_lines,
            )
            prefix = [*lines[: unreleased_idx + 1], "", _UNRELEASED_NOTE]
        else:
            prefix = list(lines[:first_release_idx])
            while prefix and not prefix[-1].strip():
                prefix.pop()
        updated_lines = [*prefix, "", *new_section_lines, "", *lines[first_release_idx:]]
    elif unreleased_idx is not None:
        new_section_lines = _merge_curated_into_section(
            lines[unreleased_idx + 1 :],
            new_section_lines,
        )
        prefix = [*lines[: unreleased_idx + 1], "", _UNRELEASED_NOTE]
        updated_lines = [*prefix, "", *new_section_lines]
    else:
        header = [
            "# Changelog",
            "",
            "All notable changes to this project will be documented in this file.",
            "",
            "The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).",
            "",
            "## [Unreleased]",
            "",
            _UNRELEASED_NOTE,
        ]
        updated_lines = [*header, "", *new_section_lines]

    return "\n".join(updated_lines).rstrip() + "\n"


def _strip_empty_subsections(section_lines: list[str]) -> list[str]:
    """Remove empty ``### <Subsection>`` blocks while preserving nonempty subsection bodies."""
    cleaned: list[str] = []
    idx = 0
    active_fence: tuple[str, int] | None = None
    while idx < len(section_lines):
        line = section_lines[idx]
        active_fence = _update_fence_state(line, active_fence)
        if active_fence is None and line.startswith("### "):
            block_end = idx + 1
            sub_fence: tuple[str, int] | None = None
            while block_end < len(section_lines):
                sub_line = section_lines[block_end]
                sub_fence = _update_fence_state(sub_line, sub_fence)
                if sub_fence is None and sub_line.startswith("### "):
                    break
                block_end += 1
            body = list(section_lines[idx + 1 : block_end])
            while body and not body[0].strip():
                body.pop(0)
            while body and not body[-1].strip():
                body.pop()
            if body:
                if cleaned and cleaned[-1].strip():
                    cleaned.append("")
                cleaned.append(line)
                cleaned.append("")
                cleaned.extend(body)
            idx = block_end
            active_fence = sub_fence
        else:
            cleaned.append(line)
            idx += 1
    return cleaned


def extract_release_notes(changelog_content: str, version: str) -> str:
    """Extract the exact markdown body for ``version`` from ``CHANGELOG.md`` content."""
    bare_version = normalize_version(version)
    lines = changelog_content.splitlines()

    start_idx: int | None = None
    end_idx = len(lines)
    active_fence: tuple[str, int] | None = None

    for idx, line in enumerate(lines):
        active_fence = _update_fence_state(line, active_fence)
        if active_fence is not None:
            continue
        match = _VERSION_HEADING_RE.match(line)
        if match is None:
            continue
        label = match.group("label").strip()
        if label.lower() == "unreleased":
            continue
        if start_idx is None:
            if normalize_version(label) == bare_version:
                start_idx = idx + 1
        else:
            end_idx = idx
            break

    if start_idx is None:
        msg = f"Version section 'v{bare_version}' not found in CHANGELOG.md."
        raise ValueError(msg)

    section_lines = _strip_empty_subsections(lines[start_idx:end_idx])
    while section_lines and not section_lines[0].strip():
        section_lines.pop(0)
    while section_lines and not section_lines[-1].strip():
        section_lines.pop()

    if not any(line.lstrip().startswith("- ") for line in section_lines):
        msg = f"Version section 'v{bare_version}' in CHANGELOG.md has no changelog entries."
        raise ValueError(msg)

    return "\n".join(section_lines) + "\n"


def _cmd_update(args: argparse.Namespace) -> int:
    """Handle the ``update`` subcommand."""
    bare_version = normalize_version(args.version)
    section = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
    if not section.strip():
        print("Error: generated changelog section is empty.", file=sys.stderr)
        return 1

    changelog_path = Path(args.changelog)
    existing = changelog_path.read_text(encoding="utf-8") if changelog_path.exists() else ""
    updated = update_changelog_content(existing, bare_version, section)
    changelog_path.write_text(updated, encoding="utf-8")
    print(f"Updated {changelog_path} with [v{bare_version}].")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    """Handle the ``extract`` subcommand."""
    changelog_path = Path(args.changelog)
    if not changelog_path.exists():
        print(f"Error: changelog file not found: {changelog_path}", file=sys.stderr)
        return 1

    content = changelog_path.read_text(encoding="utf-8")
    try:
        notes = extract_release_notes(content, args.version)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output and args.output != "-":
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(notes, encoding="utf-8")
    else:
        sys.stdout.write(notes)

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Update and extract Anomalib CHANGELOG.md release sections.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    upd_parser = subparsers.add_parser("update", help="Insert or replace a version section in CHANGELOG.md.")
    upd_parser.add_argument("--version", required=True, help="Target version (e.g. 2.7.2 or v2.7.2).")
    upd_parser.add_argument("--input", default="-", help="Generated section file path (default: stdin).")
    upd_parser.add_argument("--changelog", default="CHANGELOG.md", help="Path to CHANGELOG.md.")
    upd_parser.set_defaults(func=_cmd_update)

    ext_parser = subparsers.add_parser("extract", help="Extract release notes for a version from CHANGELOG.md.")
    ext_parser.add_argument("--version", required=True, help="Version or tag (e.g. 2.7.1, v2.7.1, lib/v2.7.1).")
    ext_parser.add_argument("--changelog", default="CHANGELOG.md", help="Path to CHANGELOG.md.")
    ext_parser.add_argument("--output", default="-", help="Output path (default: stdout).")
    ext_parser.set_defaults(func=_cmd_extract)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
