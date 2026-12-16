# RFC: Load CLI subcommands and logger backends on demand

## Summary

`anomalib --help` and `anomalib install --help` take about 12.8 s, and almost all of that is imports nothing in those
commands uses: the CLI imports the Engine, every model and every logger SDK before it parses `argv`.
Proposal: build only the selected subcommand's parser, and load the logger backends (`comet_ml`, `mlflow`, `wandb`,
`tensorboard`) only when someone asks for them. Expected payoff: `anomalib --help` drops to well under a second, and
`anomalib train --help` (and every training run) starts about 3 s sooner.

## Problem and evidence

Measured on upstream `main` at `338daa04`, Python 3.13, torch 2.15.0, lightning 2.6.6, jsonargparse 4.46.0,
x86_64 Linux. Wall times are the median of 5 runs. Run-to-run noise on this machine is roughly ±1 s, so treat
differences under 1 s as noise.

| Measurement | Value | Source |
|---|---|---|
| `anomalib --help` | 12.84 s | `time anomalib --help`, 5 runs |
| `anomalib install --help` | 12.66 s | same, `install --help` |
| `anomalib train --help` / `fit --help` / `predict --help` / `export --help` | 12.04 / 11.89 / 12.71 / 12.44 s | same |
| `import anomalib` | 0.12 s | `python -c "import anomalib"`, 5 runs |
| `import jsonargparse, rich, rich_argparse, docstring_parser` (everything the top-level parser itself needs) | 0.12 s | `time.perf_counter` around the import |
| `import lightning.pytorch` | 5.5–6.1 s | `python -c "import lightning.pytorch"`, 5 runs, two sessions |
| `anomalib --help`, broken into phases | import 9.3–10.2 s, building all 8 subcommand parsers 0.11 s, parse and print help 0.01 s | in-process `perf_counter` around `import anomalib.cli.cli`, `add_subcommands()`, `parse_args()` |
| Cumulative import time under `anomalib.cli.utils.help_formatter` | 9.01 of 9.36 s | `python -X importtime -c "import anomalib.cli.cli"` |
| Of which `anomalib.engine.accelerator.xpu` → `lightning` | 4.56 s | same trace |
| Of which `anomalib.callbacks.graph` → `anomalib.loggers` | 2.65 s (`loggers.comet` 1.38 s, `loggers.mlflow` 1.13 s) | same trace |
| Of which `anomalib.callbacks.model_loader` → `anomalib.models` | 1.71 s (`winclip` → `open_clip` 0.52 s, `vlm_ad` → `openai` 0.38 s) | same trace |
| `anomalib train --help` with the logger backends loaded lazily (throwaway prototype, not committed) | 12.76 s → 9.88 s | 5 interleaved runs each, `main()` with `argv = train --help` |
| Logger SDKs in `sys.modules` after `import anomalib.cli.cli` with that prototype | `mlflow` no, `comet_ml` no, `wandb` yes (pulled in by another import) | `"mlflow" in sys.modules` etc. |

Where the cost comes from:

- `src/anomalib/cli/cli.py:22-25` imports the pipeline registry, the help formatter and `anomalib.loggers` at module
  level, before `main()` runs.
- `src/anomalib/cli/cli.py:30-42` imports `Trainer`, `Engine`, `AnomalibModule` and `AnomalibDataModule` at module
  level, only to find out whether Lightning is installed.
- `src/anomalib/cli/cli.py:116-159` (`add_subcommands`) builds the full parser for every subcommand on every
  call, whichever one the user typed.
- `src/anomalib/cli/utils/help_formatter.py:29-41` imports `Engine` at module level to fill `DOCSTRING_USAGE`. Only
  `render_guide()` reads it, and only for `<subcommand> --help`.
- `src/anomalib/cli/pipelines.py:19-25` imports `anomalib.pipelines` (and through it `Benchmark`) at module level to
  build `PIPELINE_REGISTRY`.
- `src/anomalib/loggers/__init__.py:34-49` imports all four logger modules eagerly. Each one imports `lightning`,
  `matplotlib` and its own backend SDK. The CLI only needs `configure_logger` from this package.
- `src/anomalib/callbacks/graph.py:41` imports three logger classes at module level, only for `isinstance` checks
  inside the callback's hooks (`graph.py:88`, `:113`, `:115`).

History: the module-level `try: from anomalib.engine import Engine` in the CLI and help formatter arrived in #1748
("Remove pl dependency from Anomalib CLI & Add install subcommand"). It was meant to let `anomalib install` work
without Lightning installed. The side effect is that when Lightning *is* installed, every command, including
`install` and `--help`, pays for the full import. The pipeline registry came in #2060.

## Prior art

- pip: [`src/pip/_internal/commands/__init__.py` @ 26.3](https://github.com/pypa/pip/blob/26.3/src/pip/_internal/commands/__init__.py#L14-L132).
  `commands_dict` maps each command name to `CommandInfo(module_path, class_name, summary)`, and `create_command`
  (L121) calls `importlib.import_module` only for the command being run. Anomalib should take the same idea: a static
  table of name → summary → builder, so top-level help needs no imports.
- Lightning: [`src/lightning/pytorch/loggers/mlflow.py` @ 2.6.6](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.6/src/lightning/pytorch/loggers/mlflow.py#L40-L45).
  `mlflow` is imported only under `TYPE_CHECKING` at module level, and for real inside `experiment` (L151, L166).
  The library Anomalib's loggers wrap already treats the backend SDK as something to load on first use.
- huggingface_hub: [`src/huggingface_hub/__init__.py` @ v2.5.0](https://github.com/huggingface/huggingface_hub/blob/v2.5.0/src/huggingface_hub/__init__.py#L1178-L1261).
  `_SUBMOD_ATTRS` plus a PEP 562 module `__getattr__` keep `from huggingface_hub import X` working while importing
  nothing until `X` is touched. `anomalib.loggers` needs this pattern for four names.

## Proposal

### 1. `anomalib.loggers`: PEP 562 lazy exports

```python
# src/anomalib/loggers/__init__.py
import logging
from importlib import import_module
from typing import TYPE_CHECKING

from rich.logging import RichHandler

if TYPE_CHECKING:
    from .comet import AnomalibCometLogger
    from .mlflow import AnomalibMLFlowLogger
    from .tensorboard import AnomalibTensorBoardLogger
    from .wandb import AnomalibWandbLogger

_LAZY_LOGGERS = {
    "AnomalibCometLogger": ".comet",
    "AnomalibMLFlowLogger": ".mlflow",
    "AnomalibTensorBoardLogger": ".tensorboard",
    "AnomalibWandbLogger": ".wandb",
}
__all__ = ["configure_logger", *_LAZY_LOGGERS]


def __getattr__(name: str):  # PEP 562
    if name in _LAZY_LOGGERS:
        return getattr(import_module(_LAZY_LOGGERS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

`from anomalib.loggers import AnomalibMLFlowLogger`, `anomalib.loggers.AnomalibMLFlowLogger`, and jsonargparse class
paths such as `--trainer.logger anomalib.loggers.AnomalibMLFlowLogger` keep working, because jsonargparse's `import_object` resolves them with
`__import__(module, fromlist=[name])` and then `getattr` (jsonargparse 4.46.0 `_util.py:144-150`), and both reach a
PEP 562 `__getattr__`. A missing optional SDK now raises `ImportError` when that logger is requested. Today,
`import anomalib.loggers` prints a message and silently leaves out all four names.

`src/anomalib/callbacks/graph.py` moves its logger import into the hook methods that use it.

### 2. `anomalib.cli`: build only the subcommand being run

```python
# src/anomalib/cli/cli.py (module level: stdlib, jsonargparse, rich, anomalib.__version__,
#                          anomalib.loggers.configure_logger only)
_LIGHTNING_AVAILABLE = importlib.util.find_spec("lightning") is not None

class AnomalibCLI:
    # name -> (help summary, name of the add_*_arguments builder)
    SUBCOMMANDS: ClassVar[dict[str, tuple[str, str]]] = {
        "install":   ("Install the full-package for anomalib.", "_set_install_arguments"),
        "fit":       ("Runs the full optimization routine.", "add_trainer_arguments"),
        "validate":  ("Perform one evaluation epoch over the validation set.", "add_trainer_arguments"),
        "test":      ("Perform one evaluation epoch over the test set. ...", "add_trainer_arguments"),
        "train":     ("Fit the model and then call test on the trained model.", "add_train_arguments"),
        "predict":   ("Run inference on a model.", "add_predict_arguments"),
        "export":    ("Export the model to ONNX or OpenVINO format.", "add_export_arguments"),
        "benchmark": ("Benchmarking pipeline for evaluating anomaly detection models.", "_add_pipeline_arguments"),
    }

    @staticmethod
    def _requested_subcommand(args: Sequence[str] | None) -> str | None:
        """First token of args (or sys.argv[1:]) that names a subcommand; None if there is none."""

    def add_subcommands(self, **kwargs) -> None:
        requested = self._requested_subcommand(self._args)
        for name, (summary, builder) in self.SUBCOMMANDS.items():
            sub_parser = self.init_parser(**kwargs)
            if requested is None or name == requested:   # None: e.g. "-c cfg.yaml" only -> build all, as today
                getattr(self, builder)(sub_parser, name)  # heavy imports happen in here
            parser_subcommands.add_subcommand(name, sub_parser, help=summary)
```

- The heavy imports (`Trainer`, `Engine`, `AnomalibModule`, `AnomalibDataModule`, `DataLoader`, `update_config`,
  `anomalib.callbacks`) move into the builders and the instantiate and run methods that use them.
- `help_formatter.DOCSTRING_USAGE` becomes a function, `_docstring_usage()`. A module `__getattr__` keeps the old
  name readable.
- `pipelines.PIPELINE_REGISTRY` stays readable through a module `__getattr__` that imports `anomalib.pipelines` on
  first access. `pipeline_subcommands()` and `run_pipeline()` keep their signatures.
- `get_verbosity_subcommand()` (`help_formatter.py:71-97`) already reads the subcommand from `sys.argv` before
  parsing. `_requested_subcommand` does the same for `args`, so `Engine.from_config` (`engine/engine.py:1028-1045`,
  which passes `args=["fit", "--config", ...]`) and the tests that construct `AnomalibCLI(args=...)` keep working.

Before and after, for the user:

```text
$ anomalib --help          # before: ~12.8 s     after: target < 1 s (imports measured at 0.12 + 0.12 s)
$ anomalib install --help  # before: ~12.7 s     after: target < 1 s
$ anomalib train --help    # before: ~12.0 s     after: ~9 s (step 2 alone measured 12.76 -> 9.88 s)
```

`train`, `fit` and the other training subcommands still import Lightning (5.5–6.1 s on its own) and all models. The
models have to be imported because `--model Padim` resolves through `AnomalibModule.__subclasses__()`
(jsonargparse 4.46.0 `_typehints.py:1356-1394`, `get_all_subclass_paths`), which only lists classes that are already
imported. That limit is listed under Out of scope.

Folder layout does not change. Files touched: `cli/cli.py`, `cli/pipelines.py`, `cli/utils/help_formatter.py`,
`loggers/__init__.py`, `callbacks/graph.py`, and tests under `tests/unit/cli/` and `tests/unit/loggers/`.

## Alternatives considered

- **Make all of `anomalib.models` and `anomalib.data` lazy (SPEC 1 / `lazy_loader` style).** This would also cut the
  1.71 s model import from training commands. It loses for now for three reasons. Two open PRs edit
  `src/anomalib/models/__init__.py` (#4006, #3947). jsonargparse short names (`--model Padim`) need the subclasses
  already imported, so it needs its own registry design. And it changes the import behaviour of the most-used
  public package. It goes back in the backlog as a follow-up RFC.
- **Switch the CLI to click or typer, which have lazy command groups.** This loses because it would replace
  jsonargparse, which provides the LightningCLI-compatible YAML config surface users depend on (`--config`,
  `--print_config`, class paths).
- **Short-circuit `-h` in `main()` with a hand-written help string.** It is smaller, but it duplicates the help
  text, drifts from jsonargparse's formatting, and does nothing for `install` or for the 2.9 s logger cost in
  training commands.

## Back-compat and migration

- No public name is removed or renamed, so no deprecation is needed:
  - `anomalib.loggers.{AnomalibCometLogger, AnomalibMLFlowLogger, AnomalibTensorBoardLogger, AnomalibWandbLogger}`
    stay importable, now through `__getattr__`.
  - `anomalib.cli.pipelines.PIPELINE_REGISTRY` and `anomalib.cli.utils.help_formatter.DOCSTRING_USAGE` stay
    readable, also through `__getattr__`.
- Behaviour changes:
  - When an optional logger SDK is missing, `from anomalib.loggers import AnomalibCometLogger` raises
    `ImportError` naming the missing package. Today the import prints "install it using `anomalib install -v`" and
    the name is undefined.
  - `anomalib.cli.cli` no longer has `Trainer`, `Engine`, `AnomalibModule`, `AnomalibDataModule`, `DataLoader` or
    `Dataset` as module attributes. They were never part of `__all__`.
  - The top-level help summaries for `fit`, `validate` and `test` become fixed strings instead of the first line
    of Lightning's `Trainer.*` docstrings.

## Implementation steps

| Step | Change | Files | Base | Proof |
|---|---|---|---|---|
| 1 | Pin current behaviour. Test that top-level help lists all 8 subcommands with their summaries, that `AnomalibCLI(["fit", "--config", <yaml>], run=False)` builds model, data and engine, and that the 4 logger names import from `anomalib.loggers`. | `tests/unit/cli/test_cli_subcommands.py` (new), `tests/unit/loggers/test_init.py` (new folder) | `main` | New tests pass on current `main`. ~80 lines. |
| 2 | Lazy logger backends: PEP 562 `__getattr__` in `anomalib.loggers`, and the logger import moved into the `graph.py` hooks. | `src/anomalib/loggers/__init__.py`, `src/anomalib/callbacks/graph.py` | `main` | Step 1 tests pass. `import anomalib.loggers` leaves `mlflow` and `comet_ml` out of `sys.modules`. `anomalib train --help` median of 5 drops by ≥2 s against the same machine's baseline. ~40 lines. |
| 3 | Build subcommands on demand: static `SUBCOMMANDS` table, `_requested_subcommand`, heavy imports moved into the builders, lazy `DOCSTRING_USAGE` and `PIPELINE_REGISTRY`. | `src/anomalib/cli/cli.py`, `src/anomalib/cli/pipelines.py`, `src/anomalib/cli/utils/help_formatter.py` | `main` | Step 1 tests and `tests/integration/cli/test_cli.py` pass. `anomalib --help` and `anomalib install --help` median of 5 under 1 s. ~150 lines. |
| 4 | Lock it in: a unit test runs `python -c "import anomalib.cli.cli, anomalib.loggers, sys; ..."` in a subprocess and asserts `torch`, `lightning`, `mlflow` and `comet_ml` are not in `sys.modules`. | `tests/unit/cli/test_import_budget.py` (new) | `main` | The test fails if run against step 2's tree and passes after step 3. Checking module presence instead of wall time keeps it reliable on CI. ~30 lines. |

There is no removal step, because no names are deprecated.

## Out of scope

- A lazy `anomalib.models` and `anomalib.data` registry. It would make training-subcommand startup cheaper but needs
  its own jsonargparse resolution design, and two open PRs touch `models/__init__.py`. It is in the backlog as a
  follow-up.
- Lightning's own import time (5.5–6.1 s, mostly `torchmetrics.functional` pulling in `torchvision` and
  `transformers`). This is upstream.
- The `timm`/`dinov2` `FutureWarning`s printed during `--help`.

## Numbers to re-measure after

- `anomalib --help`, `anomalib install --help`, `anomalib train --help`, `anomalib export --help`: median of 5.
- `python -X importtime -c "import anomalib.cli.cli"`: total, and whether `torch` and `lightning` appear.
- `python -c "import anomalib.loggers"`: wall time, and which logger SDKs appear in `sys.modules`.

## Open questions for maintainers

1. Are fixed help summaries for `fit`, `validate` and `test` acceptable, instead of reading Lightning's `Trainer`
   docstrings at startup?
2. When no subcommand token is present (for example `anomalib -c cfg.yaml`), the proposal falls back to building
   every parser, which is today's behaviour. Is that path used in practice, or can it be an error?
3. Should the lazy `anomalib.models` registry follow-up wait until #4006 and #3947 land?
