from __future__ import annotations

from vvox.cli import build_parser


def test_cli_defaults_to_auto_backend():
    args = build_parser().parse_args(
        [
            "voxelize",
            "mesh.stl",
            "--pitch",
            "0.1",
            "--out-dir",
            "out",
        ]
    )

    assert args.backend == "auto"
    assert args.device == 0


def test_cli_accepts_explicit_cpu_backend():
    args = build_parser().parse_args(
        [
            "voxelize",
            "mesh.stl",
            "--pitch",
            "0.1",
            "--out-dir",
            "out",
            "--backend",
            "cpu",
        ]
    )

    assert args.backend == "cpu"
