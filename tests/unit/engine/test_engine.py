# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Engine module."""

from pathlib import Path

import pytest
import torch
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from pytest_mock import MockerFixture

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Padim


class TestEngine:
    """Test Engine configuration behavior."""

    @pytest.fixture()
    @staticmethod
    def fxt_full_config_path(tmp_path: Path) -> Path:
        """Create a complete Engine configuration file."""
        config_str = """
        seed_everything: true
        trainer:
            accelerator: auto
            strategy: auto
            devices: auto
            num_nodes: 1
            precision: null
            logger: null
            callbacks: null
            fast_dev_run: false
            max_epochs: null
            min_epochs: null
            max_steps: -1
            min_steps: null
            max_time: null
            limit_train_batches: null
            limit_val_batches: null
            limit_test_batches: null
            limit_predict_batches: null
            overfit_batches: 0.0
            val_check_interval: null
            check_val_every_n_epoch: 1
            num_sanity_val_steps: null
            log_every_n_steps: null
            enable_checkpointing: null
            enable_progress_bar: null
            enable_model_summary: null
            accumulate_grad_batches: 1
            gradient_clip_val: null
            gradient_clip_algorithm: null
            deterministic: null
            benchmark: null
            inference_mode: true
            use_distributed_sampler: true
            profiler: null
            detect_anomaly: false
            barebones: false
            plugins: null
            sync_batchnorm: false
            reload_dataloaders_every_n_epochs: 0
        logging:
            log_graph: false
        default_root_dir: results
        ckpt_path: null
        model:
            class_path: anomalib.models.Padim
            init_args:
                backbone: resnet18
                layers:
                - layer1
                - layer2
                - layer3
                pre_trained: true
                n_features: null
        data:
            class_path: anomalib.data.MVTecAD
            init_args:
                root: datasets/MVTecAD
                category: bottle
                train_batch_size: 32
                eval_batch_size: 32
                num_workers: 8
                test_split_mode: FROM_DIR
                test_split_ratio: 0.2
                val_split_mode: SAME_AS_TEST
                val_split_ratio: 0.5
                seed: null
        """
        config_dict = yaml.safe_load(config_str)
        config_file = tmp_path / "config.yaml"
        with config_file.open(mode="w") as file:
            yaml.dump(config_dict, file)
        return config_file

    @staticmethod
    def test_from_config(fxt_full_config_path: Path) -> None:
        """Test Engine.from_config."""
        with pytest.raises(FileNotFoundError):
            Engine.from_config(config_path="wrong_configs.yaml")

        engine, model, datamodule = Engine.from_config(config_path=fxt_full_config_path)
        assert isinstance(engine, Engine)
        assert isinstance(model, Padim)
        assert isinstance(datamodule, MVTecAD)
        assert datamodule.train_batch_size == 32
        assert datamodule.num_workers == 8

        override_kwargs = {
            "data.train_batch_size": 1,
            "data.num_workers": 1,
        }
        _, _, datamodule = Engine.from_config(config_path=fxt_full_config_path, **override_kwargs)
        assert datamodule.train_batch_size == 1
        assert datamodule.num_workers == 1

    @staticmethod
    def test_learning_rate_monitor_callback(tmp_path: Path) -> None:
        """Test that LearningRateMonitor is automatically added when a logger is configured."""
        model = Padim(pre_trained=False)
        engine_no_logger = Engine(logger=False)
        engine_no_logger._setup_trainer(model)  # noqa: SLF001
        assert not any(isinstance(c, LearningRateMonitor) for c in engine_no_logger.trainer.callbacks)

        engine_with_logger = Engine(logger=CSVLogger(save_dir=str(tmp_path)))
        engine_with_logger._setup_trainer(model)  # noqa: SLF001
        assert any(isinstance(c, LearningRateMonitor) for c in engine_with_logger.trainer.callbacks)


class TestAutoAcceleratorXPU:
    """Test that ``accelerator="auto"`` resolves to XPU when available."""

    @staticmethod
    def _resolved_accelerator(mocker: MockerFixture, xpu_available: bool, **engine_kwargs) -> str | None:
        mocker.patch("torch.xpu.is_available", return_value=xpu_available)
        trainer = mocker.patch("anomalib.engine.engine.Trainer")
        Engine(**engine_kwargs)._setup_trainer(Padim(pre_trained=False))  # noqa: SLF001
        return trainer.call_args.kwargs.get("accelerator")

    def test_auto_accelerator_resolves_to_xpu(self, mocker: MockerFixture) -> None:
        """No accelerator given and XPU available -> xpu."""
        assert self._resolved_accelerator(mocker, xpu_available=True) == "xpu"

    def test_explicit_auto_resolves_to_xpu(self, mocker: MockerFixture) -> None:
        """``accelerator="auto"`` and XPU available -> xpu."""
        assert self._resolved_accelerator(mocker, xpu_available=True, accelerator="auto") == "xpu"

    def test_auto_accelerator_unchanged_without_xpu(self, mocker: MockerFixture) -> None:
        """XPU unavailable -> left to Lightning (cuda/cpu)."""
        assert self._resolved_accelerator(mocker, xpu_available=False, accelerator="auto") == "auto"
        assert self._resolved_accelerator(mocker, xpu_available=False) is None

    def test_explicit_accelerator_not_overridden(self, mocker: MockerFixture) -> None:
        """Explicit accelerator is never overridden."""
        assert self._resolved_accelerator(mocker, xpu_available=True, accelerator="cpu") == "cpu"

    @staticmethod
    @pytest.mark.parametrize(
        ("engine_kwargs", "expected_index"),
        [
            ({}, 0),
            ({"devices": 1}, 0),
            ({"accelerator": "xpu", "devices": [1]}, 1),
            ({"accelerator": "xpu", "devices": "auto"}, 0),
        ],
    )
    def test_builds_trainer_on_selected_xpu_device(
        mocker: MockerFixture,
        tmp_path: Path,
        engine_kwargs: dict,
        expected_index: int,
    ) -> None:
        """Real Trainer gets a strategy rooted on the selected XPU device, not CPU or xpu:0."""
        mocker.patch("torch.xpu.is_available", return_value=True)
        mocker.patch("torch.xpu.device_count", return_value=2)
        # Padim forces ``devices=1``; drop it so the requested device reaches the strategy.
        mocker.patch.object(Padim, "trainer_arguments", new_callable=mocker.PropertyMock, return_value={})
        engine = Engine(default_root_dir=tmp_path, **engine_kwargs)
        engine._setup_trainer(Padim(pre_trained=False))  # noqa: SLF001
        assert engine.trainer.strategy.root_device == torch.device("xpu", expected_index)
