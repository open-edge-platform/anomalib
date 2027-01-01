# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for lazy import behavior and fast CLI startup."""

import subprocess
import sys
from pathlib import Path

import pytest


def test_cli_import_does_not_load_torch() -> None:
    """Verify importing AnomalibCLI does not eagerly import torch or anomalib.models."""
    code = (
        "import sys\n"
        "from anomalib.cli import AnomalibCLI\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
        "assert 'anomalib.models' not in sys.modules, 'anomalib.models was eagerly imported!'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert result.returncode == 0, f"Import test failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_cli_help_does_not_load_torch() -> None:
    """Verify running root CLI help does not eagerly import torch or vision backbones."""
    code = (
        "import sys\n"
        "from anomalib.cli.cli import AnomalibCLI\n"
        "try:\n"
        "    AnomalibCLI(['--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "assert 'torch' not in sys.modules, 'torch was imported on --help!'\n"
        "assert 'anomalib.models' not in sys.modules, 'anomalib.models was imported on --help!'\n"
        "assert 'anomalib.pipelines.benchmark' not in sys.modules, 'benchmark was imported on --help!'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert result.returncode == 0, f"Help test failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_subcommand_parser_lazy_population() -> None:
    """Verify subcommand parsers populate arguments on demand without breaking external access."""
    from anomalib.cli.cli import AnomalibCLI

    cli = AnomalibCLI(args=["install"], run=False)
    # Fit parser was not active, but accessing it through the lazy dict must populate it
    fit_parser = cli.subcommand_parsers["fit"]
    action_dests = {action.dest for action in fit_parser._actions}  # noqa: SLF001
    assert "model" in action_dests
    assert "data" in action_dests

    # Benchmark parser was not active, but accessing it through the lazy dict must populate it
    benchmark_parser = cli.subcommand_parsers["benchmark"]
    benchmark_dests = {action.dest for action in benchmark_parser._actions}  # noqa: SLF001
    assert "config" in benchmark_dests


def test_subcommand_from_config_file_populates_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that specifying a subcommand in a config file populates the subparser."""
    from jsonargparse import ArgumentParser

    from anomalib.cli.cli import AnomalibCLI, _extract_subcommand

    all_known = {"fit", "validate", "test", "train", "predict", "export", "install"}

    # Test 1: explicit 'subcommand: fit' key
    cfg_file1 = tmp_path / "config1.yaml"
    cfg_file1.write_text("subcommand: fit\n")

    assert _extract_subcommand(["--config", str(cfg_file1)], all_known) == "fit"

    def _noop(*_args: object, **_kwargs: object) -> None:
        return

    def _fake_parse_args(*_args: object, **_kwargs: object) -> dict[str, str]:
        return {"subcommand": "fit"}

    monkeypatch.setattr(AnomalibCLI, "before_instantiate_classes", _noop)
    monkeypatch.setattr(AnomalibCLI, "instantiate_classes", _noop)
    monkeypatch.setattr(ArgumentParser, "parse_args", _fake_parse_args)

    cli1 = AnomalibCLI(args=["--config", str(cfg_file1)], run=False)
    fit_parser1 = cli1.subcommand_parsers["fit"]
    dests1 = {action.dest for action in fit_parser1._actions}  # noqa: SLF001
    assert "model" in dests1
    assert "data" in dests1

    # Test 2: top-level subcommand mapping (e.g. 'fit: {...}')
    cfg_file2 = tmp_path / "config2.yaml"
    cfg_file2.write_text("fit:\n  default_root_dir: ./results\n")

    assert _extract_subcommand(["-c", str(cfg_file2)], all_known) == "fit"

    cli2 = AnomalibCLI(args=["--config", str(cfg_file2)], run=False)
    fit_parser2 = cli2.subcommand_parsers["fit"]
    dests2 = {action.dest for action in fit_parser2._actions}  # noqa: SLF001
    assert "model" in dests2
    assert "data" in dests2


def test_install_subcommand_skips_class_instantiation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that anomalib install does not instantiate classes or import heavy frameworks."""
    from anomalib.cli.cli import AnomalibCLI

    called: dict[str, bool] = {"before": False, "instantiate": False}

    def _track_before(*_args: object, **_kwargs: object) -> None:
        called["before"] = True

    def _track_instantiate(*_args: object, **_kwargs: object) -> None:
        called["instantiate"] = True

    monkeypatch.setattr(AnomalibCLI, "before_instantiate_classes", _track_before)
    monkeypatch.setattr(AnomalibCLI, "instantiate_classes", _track_instantiate)

    cli = AnomalibCLI(args=["install"], run=False)
    assert cli.subcommand == "install"
    assert not called["before"], "before_instantiate_classes was called for install!"
    assert not called["instantiate"], "instantiate_classes was called for install!"

    code = (
        "import sys\n"
        "from anomalib.cli.cli import AnomalibCLI\n"
        "cli = AnomalibCLI(args=['install'], run=False)\n"
        "cli.before_instantiate_classes()\n"
        "cli.instantiate_classes()\n"
        "assert 'torch' not in sys.modules, 'torch was imported for install!'\n"
        "assert 'lightning' not in sys.modules, 'lightning was imported for install!'\n"
        "assert 'anomalib.models' not in sys.modules, 'anomalib.models was imported for install!'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert result.returncode == 0, f"Install lazy test failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_subcommand_from_config_ignores_malformed_subcommand(tmp_path: Path) -> None:
    """Verify malformed config files do not raise in _subcommand_from_config or _extract_subcommand."""
    from anomalib.cli.cli import _extract_subcommand, _subcommand_from_config

    all_known = {"fit", "validate", "test", "train", "predict", "export", "install", "benchmark"}

    bad_list_val = tmp_path / "bad_list_val.yaml"
    bad_list_val.write_text("subcommand: [fit]\n")
    assert _subcommand_from_config(str(bad_list_val), all_known) is None
    assert _extract_subcommand(["--config", str(bad_list_val)], all_known) is None

    bad_root_list = tmp_path / "bad_root_list.yaml"
    bad_root_list.write_text("- fit\n")
    assert _subcommand_from_config(str(bad_root_list), all_known) is None


def test_subcommand_parser_dict_get_triggers_lazy_population() -> None:
    """Verify subcommand_parsers.get triggers lazy population and handles missing keys."""
    from anomalib.cli.cli import AnomalibCLI

    cli = AnomalibCLI(args=["install"], run=False)
    assert "fit" not in cli._populated_subcommands  # noqa: SLF001

    sentinel = object()
    assert cli.subcommand_parsers.get("nonexistent") is None
    assert cli.subcommand_parsers.get("nonexistent", sentinel) is sentinel

    fit_parser = cli.subcommand_parsers.get("fit")
    assert fit_parser is not None
    action_dests = {action.dest for action in fit_parser._actions}  # noqa: SLF001
    assert "model" in action_dests
    assert "data" in action_dests


def test_lazy_pipeline_parser_preserves_required_config() -> None:
    """Verify lazily populated pipeline subparsers keep Benchmark.get_parser()'s required --config."""
    from anomalib.cli.cli import AnomalibCLI
    from anomalib.pipelines.benchmark import Benchmark

    ref_parser = Benchmark.get_parser()
    ref_config_action = next(action for action in ref_parser._actions if action.dest == "config")  # noqa: SLF001

    cli = AnomalibCLI(args=["install"], run=False)
    assert "benchmark" not in cli._populated_subcommands  # noqa: SLF001

    benchmark_parser = cli.subcommand_parsers.get("benchmark")
    assert benchmark_parser is not None
    assert "config" in benchmark_parser.required_args

    lazy_config_action = next(action for action in benchmark_parser._actions if action.dest == "config")  # noqa: SLF001
    assert type(lazy_config_action) is type(ref_config_action)
    assert lazy_config_action.option_strings == ref_config_action.option_strings

    with pytest.raises(SystemExit) as exc_info:
        benchmark_parser.parse_args([])
    assert exc_info.value.code == 2

    parsed = benchmark_parser.parse_args(["--config", "bench.yaml"])
    assert parsed.config == "bench.yaml"


def test_config_file_subcommand_parses_with_real_argument_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real ArgumentParser.parse_args parses a config file defining the subcommand."""
    from anomalib.cli.cli import AnomalibCLI

    cfg_file = tmp_path / "fit_config.yaml"
    cfg_file.write_text(
        "subcommand: fit\n"
        "fit:\n"
        "  model:\n"
        "    class_path: anomalib.models.Padim\n"
        "  default_root_dir: ./custom_results\n",
    )

    def _noop(*_args: object, **_kwargs: object) -> None:
        return

    monkeypatch.setattr(AnomalibCLI, "before_instantiate_classes", _noop)
    monkeypatch.setattr(AnomalibCLI, "instantiate_classes", _noop)

    cli = AnomalibCLI(args=["--config", str(cfg_file)], run=False)
    assert cli.subcommand == "fit"
    assert cli.config["fit"]["model"]["class_path"] == "anomalib.models.Padim"
    assert cli.config["fit"]["default_root_dir"] == Path("custom_results")


def test_custom_pipeline_registration_keeps_benchmark_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify custom PIPELINE_REGISTRY entries are discovered and runnable while benchmark stays lazy."""
    from jsonargparse import ArgumentParser, Namespace

    from anomalib.cli.cli import AnomalibCLI
    from anomalib.cli.pipelines import PIPELINE_REGISTRY, pipeline_subcommands

    assert PIPELINE_REGISTRY is not None
    ran: list[str] = []

    class _DummyPipeline:
        """Custom experiment pipeline."""

        @staticmethod
        def get_parser() -> ArgumentParser:
            parser = ArgumentParser()
            parser.add_argument("--tag", type=str, required=True)
            return parser

        @staticmethod
        def run(args: Namespace | None = None) -> None:
            assert args is not None
            ran.append(args.tag)

    monkeypatch.setitem(PIPELINE_REGISTRY, "experiment", _DummyPipeline)

    subcommands = pipeline_subcommands()
    assert "benchmark" in subcommands
    assert subcommands["experiment"]["description"] == "Custom experiment pipeline."

    cli = AnomalibCLI(args=["experiment", "--tag", "v1"], run=True)
    assert cli.subcommand == "experiment"
    assert "tag" in {a.dest for a in cli.subcommand_parsers["experiment"]._actions}  # noqa: SLF001
    assert ran == ["v1"]

    code = (
        "import sys\n"
        "from jsonargparse import ArgumentParser\n"
        "from anomalib.cli.cli import AnomalibCLI\n"
        "from anomalib.cli.pipelines import PIPELINE_REGISTRY, pipeline_subcommands\n"
        "class _CustomPipeline:\n"
        "    '''Custom pipeline.'''\n"
        "    @staticmethod\n"
        "    def get_parser() -> ArgumentParser:\n"
        "        p = ArgumentParser()\n"
        "        p.add_argument('--tag', type=str, default='x')\n"
        "        return p\n"
        "    def run(self, args=None):\n"
        "        pass\n"
        "assert PIPELINE_REGISTRY is not None\n"
        "PIPELINE_REGISTRY['custom'] = _CustomPipeline\n"
        "subs = pipeline_subcommands()\n"
        "assert 'benchmark' in subs and 'custom' in subs\n"
        "assert subs['custom']['description'] == 'Custom pipeline.'\n"
        "cli = AnomalibCLI(args=['install'], run=False)\n"
        "assert 'custom' in cli.subcommand_parsers\n"
        "custom_parser = cli.subcommand_parsers.get('custom')\n"
        "assert custom_parser is not None and 'tag' in {a.dest for a in custom_parser._actions}\n"
        "assert 'torch' not in sys.modules, 'torch was imported!'\n"
        "assert 'anomalib.pipelines.benchmark' not in sys.modules, 'benchmark was imported!'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert result.returncode == 0, (
        f"Custom pipeline lazy test failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_pipeline_registry_override_delete_and_plain_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _PipelineRegistry dict operations and pipeline_subcommands with overrides, deletes, and plain dict."""
    import anomalib.cli.pipelines as pipelines_mod
    from anomalib.cli.pipelines import _PipelineRegistry, pipeline_subcommands

    class _DummyA:
        """Dummy pipeline A."""

    class _OverrideBenchmark:
        """Overridden benchmark pipeline."""

    reg = _PipelineRegistry()
    assert "benchmark" in reg
    assert len(reg) == 1
    assert list(reg) == ["benchmark"]
    assert list(reg.keys()) == ["benchmark"]

    reg["custom"] = _DummyA
    assert list(reg) == ["benchmark", "custom"]
    assert len(reg) == 2

    del reg["benchmark"]
    assert "benchmark" not in reg
    assert list(reg) == ["custom"]
    assert reg.get("benchmark") is None
    with pytest.raises(KeyError):
        _ = reg["benchmark"]

    assert reg.pop("custom") is _DummyA
    assert len(reg) == 0
    assert reg.pop("missing", "fallback") == "fallback"
    with pytest.raises(KeyError):
        reg.pop("missing")

    # Overriding "benchmark" on _PipelineRegistry uses the override's docstring
    override_reg = _PipelineRegistry()
    override_reg["benchmark"] = _OverrideBenchmark
    monkeypatch.setattr(pipelines_mod, "PIPELINE_REGISTRY", override_reg)
    assert pipeline_subcommands() == {"benchmark": {"description": "Overridden benchmark pipeline."}}

    # Deleting "benchmark" removes it from pipeline_subcommands()
    del override_reg["benchmark"]
    assert pipeline_subcommands() == {}

    # Plain dict replacement works seamlessly
    monkeypatch.setattr(pipelines_mod, "PIPELINE_REGISTRY", {"custom": _DummyA})
    assert pipeline_subcommands() == {"custom": {"description": "Dummy pipeline A."}}


def test_pipeline_registry_copy_dict_and_clear_lazy_behavior() -> None:
    """Verify _PipelineRegistry copy/dict/unpack materialize lazy entries and clear stays lazy."""
    from collections.abc import MutableMapping

    from anomalib.cli.pipelines import PIPELINE_REGISTRY, _PipelineRegistry
    from anomalib.pipelines.benchmark import Benchmark

    class _CustomPipeline:
        """Custom pipeline."""

    assert isinstance(_PipelineRegistry(), MutableMapping)
    assert not isinstance(_PipelineRegistry(), dict)

    code = (
        "import sys\n"
        "from anomalib.cli.pipelines import _PipelineRegistry\n"
        "class _Custom:\n"
        "    pass\n"
        "reg = _PipelineRegistry()\n"
        "assert 'benchmark' in reg\n"
        "assert list(reg) == ['benchmark']\n"
        "assert 'anomalib.pipelines.benchmark' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
        "reg['custom'] = _Custom\n"
        "reg.clear()\n"
        "assert len(reg) == 0\n"
        "assert list(reg) == []\n"
        "assert 'benchmark' not in reg and 'custom' not in reg\n"
        "assert 'anomalib.pipelines.benchmark' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert result.returncode == 0, f"Lazy clear test failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    for mode in ("copy", "dict", "unpack"):
        reg = _PipelineRegistry()
        reg["custom"] = _CustomPipeline
        assert reg.lazy_description("benchmark") is not None
        if mode == "copy":
            snapshot = reg.copy()
        elif mode == "dict":
            snapshot = dict(reg)
        else:
            snapshot = {**reg}
        assert type(snapshot) is dict
        assert snapshot == {"benchmark": Benchmark, "custom": _CustomPipeline}
        assert reg.lazy_description("benchmark") is None

    assert PIPELINE_REGISTRY is not None
    assert "benchmark" in PIPELINE_REGISTRY
    assert "custom" not in PIPELINE_REGISTRY
