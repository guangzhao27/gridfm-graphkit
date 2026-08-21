"""Tests for resuming an interrupted training run via ``--ckpt_path``."""

import logging
import sys
from argparse import ArgumentParser
from pathlib import Path
from unittest import mock

import pytest
import yaml
from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint

from gridfm_graphkit.cli import get_training_callbacks, main_cli
from gridfm_graphkit.__main__ import main
from gridfm_graphkit.io.param_handler import NestedNamespace


BASE_CONFIG = "tests/config/datamodule_test_base_config.yaml"
DATA_PATH = "tests/data"


# -------------------------------------------------
# Argument parsing
# -------------------------------------------------
@pytest.mark.parametrize("command", ["train", "finetune"])
def test_ckpt_path_argument_is_exposed(command):
    """``--ckpt_path`` reaches main_cli for the commands that call trainer.fit."""
    argv = [
        "gridfm_graphkit",
        command,
        "--config",
        BASE_CONFIG,
        "--data_path",
        DATA_PATH,
        "--ckpt_path",
        "some/dir/last.ckpt",
    ]
    if command == "finetune":
        argv += ["--model_path", "tests/models/dummy_model.pt"]

    with mock.patch.object(sys, "argv", argv):
        with mock.patch("gridfm_graphkit.__main__.main_cli") as mocked:
            main()

    assert mocked.call_count == 1
    assert mocked.call_args.args[0].ckpt_path == "some/dir/last.ckpt"


def test_ckpt_path_defaults_to_none():
    """Omitting the flag keeps the previous behaviour (fresh run)."""
    argv = [
        "gridfm_graphkit",
        "train",
        "--config",
        BASE_CONFIG,
        "--data_path",
        DATA_PATH,
    ]

    with mock.patch.object(sys, "argv", argv):
        with mock.patch("gridfm_graphkit.__main__.main_cli") as mocked:
            main()

    assert mocked.call_args.args[0].ckpt_path is None


# -------------------------------------------------
# Checkpoint callback configuration
# -------------------------------------------------
def test_model_checkpoint_actually_writes_last_ckpt():
    """Regression test: save_top_k=0 silently suppresses last.ckpt.

    Lightning returns early from ``_save_topk_checkpoint`` when ``save_top_k``
    is 0, so ``_last_global_step_saved`` never advances and the guard in front
    of ``_save_last_checkpoint`` never passes. ``save_last=True`` is then a
    no-op and there is nothing for ``--ckpt_path`` to resume from.
    """
    args = NestedNamespace(callbacks={"tol": 0, "patience": 10})
    callbacks = get_training_callbacks(args)

    ckpt = [c for c in callbacks if isinstance(c, ModelCheckpoint)]
    assert len(ckpt) == 1, "expected exactly one ModelCheckpoint callback"
    assert ckpt[0].save_last is True
    assert ckpt[0].save_top_k >= 1, (
        "save_top_k must be >= 1, otherwise Lightning never writes last.ckpt"
    )


# -------------------------------------------------
# End-to-end resume
# -------------------------------------------------
@pytest.fixture
def parser():
    """Argument parser mirroring the subset of CLI flags used here."""
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    sp = subparsers.add_parser("train")
    for flag in (
        "--config",
        "--data_path",
        "--log_dir",
        "--model_path",
        "--exp_name",
        "--run_name",
        "--ckpt_path",
    ):
        sp.add_argument(flag, default=None)
    return parser


def _write_config(tmp_path, epochs):
    """Copy the base test config with a different epoch budget.

    ``num_layers`` is raised to 12 because the checkpoint/early-stopping monitor
    is ``Validation layer_11_residual``, which only exists on a 12-layer model.
    """
    with open(BASE_CONFIG) as handle:
        config = yaml.safe_load(handle)
    config["training"]["epochs"] = epochs
    config["model"]["num_layers"] = 12
    path = tmp_path / f"config_{epochs}ep.yaml"
    with open(path, "w") as handle:
        yaml.safe_dump(config, handle)
    return str(path)


def test_train_writes_last_ckpt_and_resumes(tmp_path, parser, capfd, caplog):
    """A 1-epoch run leaves a last.ckpt that a 2-epoch run can continue from."""
    log_dir = tmp_path / "mlruns"

    first = parser.parse_args(
        [
            "train",
            "--config",
            _write_config(tmp_path, 1),
            "--data_path",
            DATA_PATH,
            "--log_dir",
            str(log_dir),
            "--exp_name",
            "pytest_resume",
            "--run_name",
            "first",
        ],
    )
    main_cli(first)

    checkpoints = sorted(Path(log_dir).glob("**/checkpoints/last.ckpt"))
    assert checkpoints, f"no last.ckpt written under {log_dir}"

    resumed = parser.parse_args(
        [
            "train",
            "--config",
            _write_config(tmp_path, 2),
            "--data_path",
            DATA_PATH,
            "--log_dir",
            str(log_dir),
            "--exp_name",
            "pytest_resume",
            "--run_name",
            "resumed",
            "--ckpt_path",
            str(checkpoints[-1]),
        ],
    )

    capfd.readouterr()  # drop output of the first run
    with caplog.at_level(logging.INFO):
        main_cli(resumed)

    out = capfd.readouterr()
    assert "[resume] continuing training from" in out.out + out.err
    # Lightning logs these only when optimizer/epoch state was actually loaded;
    # a silent fresh start would not produce them.
    assert "Restoring states from the checkpoint path" in caplog.text
    assert "Restored all states" in caplog.text
