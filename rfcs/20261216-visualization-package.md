# RFC: Move image rendering into a torch-free `anomalib-visualization` workspace package

- Status: proposed
- Author: anomalibbot (architect)
- Date: 2026-12-16
- Measured on: `main` @ `88bf561a`, Linux x86_64, 112 cores, Python 3.13.5

## Summary

Rendering an anomaly map or a mask with Anomalib today means installing the whole training stack
and importing Lightning: `anomalib.visualization` loads 5,433 modules in about 5.2 s, even though the
rendering code only needs NumPy and Pillow. This RFC moves the rendering primitives into a new
distribution, `anomalib-visualization` (import name `anomalib_visualization`), kept in this repo as a
uv workspace member under `packages/`. `anomalib` depends on it and re-exports every current name,
so no user code changes. A prototype renders pixel-identical output for the 22 cases tested. It
imports in 0.14 s with 205 modules and needs only NumPy and Pillow (70 MiB installed).

## Problem and evidence

| Measurement                                                         | Value                                                                                                                                                                                                                                                                                          | Source                                                                                                           |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `import anomalib.visualization`, wall time                          | median 5.18 s of 5 (5.17 to 5.23 s), 5,433 modules in `sys.modules`; `torch`, `lightning`, `torchvision`, `anomalib.data`, `cv2`, `matplotlib`, `kornia` all loaded                                                                                                                            | `python -c "import time,sys; t=time.perf_counter(); import anomalib.visualization; ..."` in a subprocess, 5 runs |
| `import anomalib.visualization.image.functional`                    | median 5.20 s of 5, same 5,433 modules (the package `__init__` runs first)                                                                                                                                                                                                                     | same, 5 runs                                                                                                     |
| `import anomalib.utils.visualization` (legacy)                      | median 5.54 s of 5, 5,494 modules (adds `skimage`)                                                                                                                                                                                                                                             | same, 5 runs                                                                                                     |
| Where the time goes                                                 | `lightning.pytorch` 4.59 s cumulative, pulled in by `anomalib.visualization.base`; `anomalib.visualization.image.item_visualizer` 0.88 s (via `anomalib.data`)                                                                                                                                 | `python -X importtime -c "import anomalib.visualization.image.functional"`                                       |
| Install closure of `anomalib` (base deps) + `torch` + `torchvision` | 94 distributions, 5,907 MiB, or 1,832 MiB without the 19 `nvidia-*`/`triton`/`cuda` wheels (torch 2.15.0 from PyPI)                                                                                                                                                                            | sum of `RECORD` file sizes over the dependency closure in the dev venv                                           |
| Install closure of `numpy` + `pillow`                               | 2 distributions, 70 MiB (73 MiB `site-packages`)                                                                                                                                                                                                                                               | same script; fresh venv                                                                                          |
| Torch-free prototype of `functional.py`, import                     | median 0.143 s of 5 warm runs, 205 modules, `torch` not loaded, Python 3.13.5 venv with only the prototype wheel + `numpy` + `pillow`                                                                                                                                                          | `python -c "import time; ...; import anomalib_visualization.functional"`                                         |
| Prototype pixel parity with current code                            | 22 of 22 cases identical (max abs diff 0): palette for all 256 levels, `visualize_anomaly_map` (NumPy and tensor, default/normalize/no colormap), `visualize_mask` (NumPy bool, tensor bool/uint8/float, modes binary/contour/fill), `visualize_image` (CHW and 1HW tensors), `overlay_images` | parity script comparing outputs of both modules on the same seeded inputs                                        |
| Prototype diff against `functional.py`                              | 33 insertions, 28 deletions                                                                                                                                                                                                                                                                    | `git diff --no-index --shortstat`                                                                                |
| Tests that pin rendering output today                               | 4 tests, all for `np_to_pil_image`; nothing checks colormap, mask modes, overlays, text, tensor inputs or `visualize_image_item` pixels                                                                                                                                                        | `tests/unit/visualization/image/test_functional.py`                                                              |
| Churn, last 12 months                                               | 1 commit touched `src/anomalib/visualization/`                                                                                                                                                                                                                                                 | `git log --since=2025-12-16`                                                                                     |
| Separate jet colormap implementations                               | 4: `apply_colormap` (Pillow palette), `anomaly_map_to_color_map` (`cv2.COLORMAP_JET`), Studio `model_service.py` (`cv2.COLORMAP_JET` with score-weighted alpha), plus Studio's own overlay compositing                                                                                         | `grep` for `COLORMAP_JET`, `apply_colormap`, `addWeighted`, `alpha_composite`                                    |

What ties rendering to torch and Lightning:

- `src/anomalib/visualization/base.py:32`: `from lightning.pytorch import Callback`. `Visualizer` (line 35)
  is a Lightning callback, and `src/anomalib/visualization/__init__.py:32` imports it first, so every
  `anomalib.visualization.*` import pays for Lightning.
- `src/anomalib/visualization/image/functional.py:39-42` imports `torch`, `torch.nn.functional` and
  `torchvision.transforms.functional.to_pil_image`. Torch is used in only four places:
  - building the 256-entry jet palette with `F.interpolate` (lines 264-268);
  - `isinstance(..., torch.Tensor)` branches that call `to_pil_image` (lines 542, 620, 735).
- `src/anomalib/visualization/image/item_visualizer.py:38` imports `ImageItem, NumpyImageItem` from
  `anomalib.data` for type hints only. The function reads the item with `getattr` (lines 338-366), so it
  already works on any object with those attributes. Line 39 imports `convert_to_title_case` from
  `anomalib.utils.path` (a string helper).
- `ImageVisualizer` (`src/anomalib/visualization/image/visualizer.py:55`) is a Lightning callback
  (`on_test_batch_end` line 340, `on_predict_batch_end` line 381). Every model's
  `configure_visualizer` and `src/anomalib/models/components/base/anomalib_module.py:65` use it. It
  belongs in `anomalib` and stays there.

Coupling (grimp, `anomalib` package): `anomalib.visualization` is imported by 34 model
`lightning_model.py` files, `anomalib_module.py` and `pipelines.tiled_ensemble.components.visualization`.
Its outgoing imports are `anomalib.data` (`item_visualizer.py:38`; `visualizer.py:41` and `:267`),
`anomalib.models` (`visualizer.py:42`, `TYPE_CHECKING`) and `anomalib.utils.path`. Only `visualizer.py`
needs `anomalib`; `functional.py` needs nothing from it.

Packaging constraints:

- Root `pyproject.toml:12`: `requires-python = ">=3.11"`.
- Studio `application/backend/pyproject.toml:7`: `requires-python = ">=3.13,<3.14"`. Studio uses the
  library through a path source (`:92`, `anomalib = { path = "../../", editable = true }`).
- The release build is `python -m build` at the repo root
  (`.github/workflows/_reusable-artifact-builder.yaml:108`), so it builds only one distribution.

## Prior art

- uv workspaces, [`docs/concepts/projects/workspaces.md` @ 0.13.16](https://github.com/astral-sh/uv/blob/0.13.16/docs/concepts/projects/workspaces.md#L162-L205):
  workspaces are for "splitting a codebase into smaller, composable packages" with a single lockfile.
  They enforce one `requires-python` (the intersection of all members), and the docs recommend path
  dependencies when members' requirements conflict. For Anomalib this means the new package and the
  library (both `>=3.11`) can share a workspace, but Studio (`>=3.13,<3.14`) must stay a path dependency.
- pydantic-ai, [`pyproject.toml` @ v2.81.0](https://github.com/pydantic/pydantic-ai/blob/v2.81.0/pyproject.toml#L102-L122),
  [`pydantic_graph/pyproject.toml`](https://github.com/pydantic/pydantic-ai/blob/v2.81.0/pydantic_graph/pyproject.toml#L48-L64),
  [`pydantic_ai_slim/pyproject.toml`](https://github.com/pydantic/pydantic-ai/blob/v2.81.0/pydantic_ai_slim/pyproject.toml#L69):
  the root lists members (`pydantic_graph`, ...) under `[tool.uv.workspace]` and `{ workspace = true }`
  sources. `pydantic-graph` has 4 dependencies and its own import package. The bigger package pins it
  lock-step (`"pydantic-graph=={{ version }}"`). Anomalib can copy this: a small leaf member with its own
  import name, pinned lock-step by the main distribution.
- Roboflow supervision, [`pyproject.toml` @ 0.34.0](https://github.com/roboflow/supervision/blob/0.34.0/pyproject.toml#L64-L75),
  [`annotators/core.py`](https://github.com/roboflow/supervision/blob/0.34.0/src/supervision/annotators/core.py#L11-L17):
  a widely used annotation and visualization library with no torch dependency. Its annotators work on
  NumPy arrays and Pillow images, so model outputs are converted at the edge. Anomalib's rendering
  primitives can follow the same split: NumPy/Pillow inside, tensor conversion at the boundary.

## Proposal

### Folder trees

Before:

```text
pyproject.toml                      # anomalib, no [tool.uv.workspace]
src/anomalib/visualization/
├── __init__.py                     # Visualizer, ImageVisualizer, visualize_* re-exports
├── base.py                         # Visualizer(lightning Callback)
└── image/
    ├── __init__.py
    ├── functional.py               # rendering primitives (torch + torchvision + Pillow)
    ├── item_visualizer.py          # visualize_image_item (imports anomalib.data)
    └── visualizer.py               # ImageVisualizer(Visualizer)
application/backend/pyproject.toml  # anomalib-studio, path source to ../../
```

After:

```text
pyproject.toml                      # anomalib; [tool.uv.workspace] members = ["packages/anomalib-visualization"]
packages/anomalib-visualization/
├── pyproject.toml                  # name = "anomalib-visualization", deps: numpy, pillow
├── README.md
└── src/anomalib_visualization/
    ├── __init__.py                 # public names below
    ├── functional.py               # moved from anomalib/visualization/image/functional.py, torch removed
    └── item.py                     # visualize_image_item + ImageItemLike Protocol
src/anomalib/visualization/
├── __init__.py                     # unchanged names
├── base.py                         # unchanged (Lightning callback)
└── image/
    ├── __init__.py                 # unchanged names
    ├── functional.py               # re-export shim: from anomalib_visualization.functional import ...
    ├── item_visualizer.py          # re-export shim: from anomalib_visualization.item import ...
    └── visualizer.py               # ImageVisualizer, now imports primitives from anomalib_visualization
application/backend/pyproject.toml  # unchanged; stays a path dependency (requires-python conflict)
```

### Declarations

`packages/anomalib-visualization/pyproject.toml`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "anomalib-visualization"
version = "2.10.0"            # lock-step with anomalib (open question 2)
requires-python = ">=3.11"
license = "Apache-2.0"        # hatchling rejects `license = { file = "../../LICENSE" }`; LICENSE is copied in
dependencies = ["numpy", "pillow>=13.0.0"]
```

Root `pyproject.toml` additions:

```toml
dependencies = [
    # ...
    "anomalib-visualization==2.10.0",
]

[tool.uv.workspace]
members = ["packages/anomalib-visualization"]

[tool.uv.sources]
anomalib-visualization = { workspace = true }
```

`anomalib_visualization` public API: exactly the functions in today's
`anomalib.visualization.image.functional` and `item_visualizer`:

```python
# anomalib_visualization/__init__.py
from .functional import (
    add_text_to_image, apply_colormap, create_image_grid, overlay_image, overlay_images,
    np_to_pil_image, visualize_anomaly_map, visualize_gt_mask, visualize_image, visualize_mask,
    visualize_pred_mask,
)
from .item import ImageItemLike, visualize_image_item

# anomalib_visualization/item.py
class ImageItemLike(Protocol):
    """Any object with optional image, image_path, gt_mask, pred_mask, anomaly_map, ... attributes."""

def visualize_image_item(item: ImageItemLike, fields: list[str] | None = None, ...) -> Image.Image | None: ...
```

How torch comes out of `functional.py`:

- The palette is built with `np.interp` on the same sample positions that
  `F.interpolate(mode="bilinear", align_corners=False)` uses, so all 256 entries are identical.
- Tensor inputs are duck-typed (`hasattr(x, "detach") and hasattr(x, "cpu")`) and converted with
  `x.detach().cpu().numpy()`. CHW tensors are transposed to HWC, then go through the existing
  `np_to_pil_image`. `torch` is never imported.

### Usage

```python
# Unchanged: everything that works today keeps working
from anomalib.visualization import ImageVisualizer, visualize_anomaly_map
from anomalib.visualization.image.functional import visualize_gt_mask

# New: render on an edge box that has only `pip install anomalib-visualization`
from anomalib_visualization import overlay_images, visualize_anomaly_map, visualize_image
overlay = overlay_images(visualize_image(frame), visualize_anomaly_map(anomaly_map), alpha=0.5)
```

### Prototype checks (not committed)

In a scratch copy of the repo, with `packages/anomalib-visualization` added as above:

- root `uv lock`: resolved 415 packages and added the member;
- Studio `uv lock` in `application/backend`: resolved 259 packages and picked up the member as an
  editable path through the root's workspace source (17 added lock lines);
- `uv build --package anomalib-visualization`: built a 5-file wheel;
- the root `anomalib` wheel contained no `packages/` or `anomalib_visualization` files;
- the member wheel, installed alone into a Python 3.11 venv (`numpy`, `pillow` and the wheel only),
  rendered an overlay and a contour mask without importing `torch`.

## Alternatives considered

1. **Make `anomalib.visualization` torch-free but keep it in `anomalib`.** This removes the import cost
   for `functional.py` once the package `__init__` stops importing `base.py` first. But nobody can install
   the renderer without `anomalib`'s base dependencies (94 distributions, 1.8 to 5.9 GiB), which is the
   cost that matters for edge inference and services. It loses on the main goal.
2. **A path dependency instead of a workspace member** (the way Studio uses the library). This gives a
   second lockfile to keep in sync for no gain. uv recommends path dependencies only when requirements
   conflict, and this member has the same `requires-python` as the root. Studio keeps its path
   dependency because its `requires-python` does conflict.
3. **A separate repository.** This splits CI and makes every Anomalib release wait for another repo's
   release. The code changed once in 12 months, so separate release cadences buy nothing.
4. **Make `torch`/`lightning` optional extras of `anomalib` itself.** This would also enable light
   installs, but it touches every subpackage and the CLI. Its blast radius is far larger than this RFC's.

## Back-compat and migration

- Every public name in `anomalib.visualization`, `anomalib.visualization.image`,
  `anomalib.visualization.image.functional` and `anomalib.visualization.image.item_visualizer` keeps
  working as a re-export. Nothing is deprecated, so there is no removal step.
- New public names: the `anomalib-visualization` distribution, the `anomalib_visualization` package, and
  `ImageItemLike`.
- Behaviour change, tensor inputs only: a float tensor with values outside [0, 1] is converted like the
  equivalent NumPy array is today (`np_to_pil_image`: `astype(uint8)`), not with torchvision's
  `mul(255).byte()`, which wraps around. Measured: a float anomaly map spanning 0 to 255 differs in
  12,240 of 12,288 pixels, and one spanning 0 to 2 in 12,237 of 12,288. Float tensors in [0, 1] and uint8
  tensors are identical. This goes in the changelog under Changed (open question 3).
- `get_visualize_function` and `get_field_kwargs` look names up with `sys.modules[__name__]`
  (`functional.py:1025`, `:1112`). After the move they resolve in `anomalib_visualization.functional`.
  Code that monkeypatches `anomalib.visualization.image.functional.visualize_<field>` would no longer
  affect `visualize_image_item`. No such use exists in the repo, `docs/` or `examples/`.
- `pip install anomalib` installs `anomalib-visualization` automatically through the pinned dependency.

## Implementation steps

| Step | Change                                                                            | Base              | Size                            |
| ---- | --------------------------------------------------------------------------------- | ----------------- | ------------------------------- |
| 1    | Pin current rendering with golden pixel tests                                     | `main`            | ~150 lines                      |
| 2    | Add the workspace package, move the code, leave re-export shims, build both dists | `feature/v2.10.0` | ~250 lines, mostly a git rename |
| 3    | Migrate internal callers and docs to `anomalib_visualization`                     | `feature/v2.10.0` | ~60 lines                       |
| 4    | Lock it in: torch-free import check in CI                                         | `feature/v2.10.0` | ~40 lines                       |

**Step 1: pin current rendering.**

- Change: golden tests that hash output pixels for `apply_colormap` (all 256 levels), `visualize_anomaly_map`,
  `visualize_mask` (3 modes), `visualize_gt_mask`/`visualize_pred_mask`, `visualize_image`, `overlay_images`,
  `add_text_to_image` (default font) and `visualize_image_item` on a `NumpyImageItem`, for NumPy and tensor
  inputs. The float-tensor-outside-[0,1] case is a separate, named test.
- Files: `tests/unit/visualization/image/test_functional_golden.py` (new).
- Proof: the new tests pass on current `main`.

**Step 2: add the package and move the code.**

- Change: create `packages/anomalib-visualization`; move `functional.py` (torch removed as above) and
  `visualize_image_item` (with `ImageItemLike` and a private copy of the title-case helper); leave re-export
  shims at the old paths. Add `[tool.uv.workspace]`, the source and the pinned dependency to the root;
  regenerate both lockfiles. Build both distributions in the artifact builder and check both versions in the
  version check. Changelog entry under Added and Changed.
- Files: `packages/anomalib-visualization/**` (new), `src/anomalib/visualization/image/functional.py`,
  `src/anomalib/visualization/image/item_visualizer.py`, `pyproject.toml`, `uv.lock`,
  `application/backend/uv.lock`, `.github/workflows/_reusable-artifact-builder.yaml`,
  `.github/workflows/_reusable-version-check.yaml`, `CHANGELOG.md`.
- Proof: step 1 tests pass with only the float-outside-[0,1] expected value updated. `uv lock --check` passes
  at the root and in `application/backend`. `uv build --all-packages` writes 2 wheels and `twine check` passes.

**Step 3: migrate internal callers and docs.**

- Change: `ImageVisualizer` and the tiled-ensemble visualization component import from
  `anomalib_visualization`. The visualization how-to gets a "render without the training stack" section, and
  the reference docs gain an `anomalib_visualization` page.
- Files: `src/anomalib/visualization/image/visualizer.py`,
  `src/anomalib/pipelines/tiled_ensemble/components/visualization.py`,
  `docs/source/markdown/guides/how_to/visualization/visualize_image.md`,
  `docs/source/markdown/guides/reference/visualization/index.md`.
- Proof: `tests/unit/visualization`, `tests/integration/utils/test_visualizer.py`,
  `tests/unit/pipelines/tiled_ensemble` and `tests/integration/pipelines/test_tiled_ensemble.py` pass; docs build.

**Step 4: lock it in.**

- Change: a CI job (or pytest subprocess) runs
  `uv run --isolated --no-project --with ./packages/anomalib-visualization python -c "..."` and asserts that
  `torch`, `torchvision`, `lightning` and `anomalib` are not in `sys.modules` after
  `import anomalib_visualization`. A unit test asserts that the member's `[project].dependencies` stays
  `numpy` and `pillow`.
- Files: `tests/unit/ci/test_visualization_package.py` (new), `.github/workflows/pr.yaml` or
  `_reusable-test-suite.yaml`.
- Proof: the check fails if `import torch` is added to `anomalib_visualization/functional.py`, and passes otherwise.

Before step 2 can be released, a maintainer must create the `anomalib-visualization` project on PyPI and
add this repo's release workflow as its trusted publisher. Otherwise `pip install anomalib==2.10.0` would
fail to resolve the new dependency.

## Out of scope

- Moving Studio's renderer (`application/backend/src/utils/visualization.py`, the heatmap encoding in
  `services/model_service.py`) onto the package. Studio draws with OpenCV on BGR frames, uses
  score-weighted alpha, and ships the heatmap as base64 RGBA PNG. This package makes that migration
  possible, but it needs its own visual sign-off.
- The legacy `anomalib.utils.visualization` package, `callbacks/visualizer.py` (`_VisualizationCallback`)
  and the cv2 render helpers in `utils/post_processing.py`. In this repo they are used only by each
  other, by a `TYPE_CHECKING` import in `deploy/inferencers/base_inferencer.py:32` and by
  `tests/unit/utils/test_visualizer.py`. Deprecating them is a separate, small RFC.
- A composable annotation/layout API on top of these primitives.
- `Visualizer` and `ImageVisualizer` themselves. They are Lightning callbacks and stay in `anomalib`.

## Numbers to re-measure after

- `import anomalib_visualization` in an isolated env: modules loaded (205 in the prototype), wall time
  (0.143 s median), `torch` absent.
- Install closure of `anomalib-visualization`: 3 distributions (the package plus NumPy and Pillow,
  about 70 MiB).
- `import anomalib.visualization`: expected unchanged at about 5.2 s, because it still imports the
  Lightning callback.
- Step 1 golden tests: all identical except the documented float-tensor case.

## Open questions for maintainers

1. Name: `anomalib-visualization` / `anomalib_visualization` (proposed), or the shorter `anomalib-viz`
   / `anomalib_viz`? Both are unclaimed on PyPI today.
2. Versioning: lock-step with an exact pin (`anomalib-visualization==X.Y.Z`, as pydantic-ai does), or
   independent versions with a lower bound? Lock-step keeps one tag and one release but means bumping
   two `pyproject.toml` files in release prep.
3. Float tensors outside [0, 1]: accept the change to match the NumPy path (proposed), or keep
   torchvision's wrap-around behaviour exactly?
4. Should the package stay NumPy + Pillow only (proposed; today's `functional.py` uses only Pillow for
   drawing), or should OpenCV be allowed as a dependency for a future Studio migration?
5. Who creates the PyPI project and trusted publisher, and should the first `anomalib-visualization`
   release ship with `v2.10.0`?
