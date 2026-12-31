# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anomalib pipeline subcommands.

This module provides functionality for managing and running Anomalib pipelines through
the CLI. It includes support for benchmarking and other pipeline operations.
"""

import importlib.util
import logging
from collections.abc import Iterator, MutableMapping
from typing import Any

from jsonargparse import Namespace

from anomalib.cli.utils.help_formatter import get_short_docstring

logger = logging.getLogger(__name__)


class _PipelineRegistry(MutableMapping[str, Any]):
    """Lazy mapping for pipeline classes to defer importing heavy dependencies."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._lazy_subcommands: dict[str, str] = {
            "benchmark": "Benchmarking pipeline for evaluating anomaly detection models.",
        }

    def _all_keys(self) -> list[str]:
        return list(dict.fromkeys([*self._lazy_subcommands, *self._data]))

    def __setitem__(self, key: str, value: Any) -> None:  # noqa: ANN401
        self._data[key] = value
        self._lazy_subcommands.pop(key, None)

    def __getitem__(self, key: str) -> Any:  # noqa: ANN401
        if key in self._data:
            return self._data[key]
        if key in self._lazy_subcommands and key == "benchmark":
            from anomalib.pipelines.benchmark import Benchmark

            self[key] = Benchmark
            return Benchmark
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return key in self._data or key in self._lazy_subcommands

    def __iter__(self) -> Iterator[str]:
        return iter(self._all_keys())

    def __len__(self) -> int:
        return len(self._all_keys())

    def __delitem__(self, key: str) -> None:
        in_data = key in self._data
        in_lazy = key in self._lazy_subcommands
        if not in_data and not in_lazy:
            raise KeyError(key)
        if in_data:
            del self._data[key]
        self._lazy_subcommands.pop(key, None)

    def clear(self) -> None:
        """Remove all registered and lazy built-in pipeline entries."""
        self._data.clear()
        self._lazy_subcommands.clear()

    def copy(self) -> dict[str, Any]:
        """Return a materialized shallow copy including lazy pipeline entries."""
        return {k: self[k] for k in self}

    def lazy_description(self, key: str) -> str | None:
        """Return static description for an unloaded lazy subcommand, or None."""
        return self._lazy_subcommands.get(key)


if importlib.util.find_spec("anomalib.pipelines") is not None:
    PIPELINE_REGISTRY: MutableMapping[str, Any] | None = _PipelineRegistry()
else:
    PIPELINE_REGISTRY = None


def pipeline_subcommands() -> dict[str, dict[str, str]]:
    """Get available pipeline subcommands.

    Returns:
        dict[str, dict[str, str]]: Dictionary mapping subcommand names to their descriptions.

    Example:
        Pipeline subcommands are available only if the pipelines are installed::

        >>> pipeline_subcommands()
        {
            'benchmark': {
                'description': 'Run benchmarking pipeline for model evaluation'
            }
        }
    """
    if PIPELINE_REGISTRY is None:
        return {}

    result: dict[str, dict[str, str]] = {}
    for name in PIPELINE_REGISTRY:
        if isinstance(PIPELINE_REGISTRY, _PipelineRegistry) and (
            (desc := PIPELINE_REGISTRY.lazy_description(name)) is not None
        ):
            result[name] = {"description": desc}
        else:
            result[name] = {"description": get_short_docstring(PIPELINE_REGISTRY[name])}
    return result


def run_pipeline(args: Namespace) -> None:
    """Run a pipeline with the provided arguments.

    Args:
        args (Namespace): Arguments for the pipeline, including the subcommand
            and configuration.

    Raises:
        ValueError: If pipelines are not available in the current installation.

    Note:
        This feature is experimental and may change or be removed in future versions.
    """
    logger.warning("This feature is experimental. It may change or be removed in the future.")
    if PIPELINE_REGISTRY is not None:
        subcommand = args.subcommand
        config = args[subcommand]
        PIPELINE_REGISTRY[subcommand]().run(config)
    else:
        msg = "Pipeline is not available"
        raise ValueError(msg)
