from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TextIO

from vvox.errors import InvalidMeshError, VoxelizerError
from vvox.io import write_result
from vvox.pipeline import voxelize_mesh, voxelize_mesh_on_grid
from vvox.types import MeshRepairReport, VoxelizationDiagnostics

ISSUE_LABELS = {
    "non_watertight": "non-watertight mesh",
    "multiple_components": "multiple connected components",
    "open_boundaries": "open boundary edges",
    "nonmanifold_edges": "non-manifold edges",
    "degenerate_faces": "degenerate faces",
    "duplicate_faces": "duplicate faces",
    "broken_faces": "broken faces",
    "inconsistent_winding": "inconsistent face winding",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vvox",
        description="CPU/CUDA voxelizer for STL/OBJ/3MF meshes with automatic repair.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    voxelize_parser = subparsers.add_parser(
        "voxelize", help="Voxelize a mesh into dense and/or sparse occupancy grids."
    )
    voxelize_parser.add_argument(
        "mesh", type=Path, help="Input STL, OBJ, or 3MF mesh path."
    )
    voxelize_parser.add_argument(
        "--pitch", type=float, required=True, help="Voxel pitch in mesh units."
    )
    voxelize_parser.add_argument(
        "--outputs",
        type=str,
        default="dense,sparse",
        help="Comma-separated output list: dense,sparse",
    )
    voxelize_parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output directory."
    )
    voxelize_parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution backend; auto prefers CUDA and falls back to CPU.",
    )
    voxelize_parser.add_argument(
        "--device", type=int, default=0, help="CUDA device index (CUDA only)."
    )
    voxelize_parser.add_argument(
        "--padding-voxels",
        type=int,
        default=1,
        help="Padding voxels around the mesh AABB.",
    )
    voxelize_parser.add_argument(
        "--shape-xyz",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        default=None,
        help="Use a caller-defined voxel grid with this x/y/z shape instead of deriving a mesh AABB grid.",
    )
    voxelize_parser.add_argument(
        "--origin-xyz",
        type=float,
        nargs=3,
        metavar=("X0", "Y0", "Z0"),
        default=None,
        help="Lower x/y/z corner of the caller-defined voxel grid in mesh units.",
    )
    voxelize_parser.add_argument(
        "--memory-limit-gb",
        type=float,
        default=None,
        help="Optional selected-backend working-memory budget in GiB.",
    )
    voxelize_parser.add_argument(
        "--no-repair",
        action="store_true",
        help="Disable mesh repair and require the input mesh to be valid.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "voxelize":
        outputs = tuple(
            part.strip() for part in args.outputs.split(",") if part.strip()
        )
        fixed_grid_requested = args.shape_xyz is not None or args.origin_xyz is not None
        if fixed_grid_requested and (args.shape_xyz is None or args.origin_xyz is None):
            parser.error("--shape-xyz and --origin-xyz must be provided together")
        try:
            if fixed_grid_requested:
                result = voxelize_mesh_on_grid(
                    args.mesh,
                    shape_xyz=tuple(args.shape_xyz),
                    origin_xyz=tuple(args.origin_xyz),
                    pitch=args.pitch,
                    outputs=outputs,
                    backend=args.backend,
                    device=args.device,
                    memory_limit_gb=args.memory_limit_gb,
                    repair=not args.no_repair,
                )
            else:
                result = voxelize_mesh(
                    args.mesh,
                    pitch=args.pitch,
                    outputs=outputs,
                    backend=args.backend,
                    device=args.device,
                    padding_voxels=args.padding_voxels,
                    memory_limit_gb=args.memory_limit_gb,
                    repair=not args.no_repair,
                )
        except InvalidMeshError as exc:
            if exc.repair_report is not None:
                _print_repair_summary(exc.repair_report, stream=sys.stderr)
            raise SystemExit(str(exc)) from exc
        except VoxelizerError as exc:
            raise SystemExit(str(exc)) from exc

        write_result(result, args.out_dir)
        if result.repair_report is not None:
            _print_repair_summary(result.repair_report, stream=sys.stdout)
        if result.diagnostics is not None and result.diagnostics.has_details:
            _print_voxelization_diagnostics(result.diagnostics, stream=sys.stdout)


def _print_repair_summary(report: MeshRepairReport, *, stream: TextIO) -> None:
    issues_found = _format_issue_codes(report.issues_found)
    fixed_issues = _format_issue_codes(report.fixed_issues)
    remaining_issues = _format_issue_codes(report.remaining_issues)
    fix_counts = report.fix_counts

    observed_components = max(
        report.initial.component_count, report.after_cleanup.component_count
    )
    observed_boundary_edges = max(
        report.initial.boundary_edge_count, report.after_cleanup.boundary_edge_count
    )
    observed_nonmanifold = max(
        report.initial.nonmanifold_edge_count,
        report.after_cleanup.nonmanifold_edge_count,
    )
    observed_degenerate = max(
        report.initial.degenerate_face_count, report.after_cleanup.degenerate_face_count
    )
    observed_duplicate = max(
        report.initial.duplicate_face_count, report.after_cleanup.duplicate_face_count
    )

    print("Mesh repair summary:", file=stream)
    print(f"  issues found: {issues_found}", file=stream)
    print(f"  fixed issues: {fixed_issues}", file=stream)
    print(f"  remaining issues: {remaining_issues}", file=stream)
    print(
        "  topology: "
        f"components {observed_components}->{report.final.component_count}, "
        f"boundary edges {observed_boundary_edges}->{report.final.boundary_edge_count}, "
        f"non-manifold edges {observed_nonmanifold}->{report.final.nonmanifold_edge_count}",
        file=stream,
    )
    print(
        "  geometry: "
        f"degenerate faces {observed_degenerate}->{report.final.degenerate_face_count}, "
        f"duplicate faces {observed_duplicate}->{report.final.duplicate_face_count}, "
        f"faces delta {fix_counts['face_count_delta']}, vertices delta {fix_counts['vertex_count_delta']}",
        file=stream,
    )
    if report.attempted_repair:
        backend = report.repair_backend or "unknown"
        print(
            f"  advanced repair: attempted via {backend}, success={report.repair_succeeded}",
            file=stream,
        )
    else:
        print(
            f"  advanced repair: not needed, success={report.repair_succeeded}",
            file=stream,
        )

    applied_actions = [action.detail for action in report.actions if action.applied]
    if applied_actions:
        print(f"  applied fixes: {'; '.join(applied_actions)}", file=stream)
    if report.notes:
        print(f"  notes: {'; '.join(report.notes)}", file=stream)


def _print_voxelization_diagnostics(
    diagnostics: VoxelizationDiagnostics, *, stream: TextIO
) -> None:
    print("Voxelization diagnostics:", file=stream)
    print(
        f"  backend: {diagnostics.backend}, semantics: v{diagnostics.semantics_version}",
        file=stream,
    )
    print(
        "  robust columns: "
        f"float32 certain {diagnostics.float32_columns}, "
        f"float32 uncertain {diagnostics.float32_uncertain}, "
        f"float64 resolved {diagnostics.float64_resolved}, "
        f"exact resolved {diagnostics.exact_resolved}, "
        f"unresolved {diagnostics.unresolved_columns}",
        file=stream,
    )
    if diagnostics.uncertainty_reasons:
        reasons = ", ".join(
            f"{name}={count}" for name, count in diagnostics.uncertainty_reasons
        )
        print(f"  uncertainty reasons: {reasons}", file=stream)
    if not diagnostics.parity_fallback_applied:
        return
    print(
        "  odd parity columns: "
        f"detected {diagnostics.odd_columns_detected}, "
        f"resolved {diagnostics.odd_columns_resolved}, "
        f"remaining {diagnostics.odd_columns_remaining}",
        file=stream,
    )
    if diagnostics.applied_fallbacks:
        applied = ", ".join(
            f"({dx:.4f}, {dy:.4f}) -> {resolved_columns}"
            for dx, dy, resolved_columns in diagnostics.applied_fallbacks
        )
        print(f"  sub-voxel fallbacks: {applied}", file=stream)


def _format_issue_codes(issues: tuple[str, ...]) -> str:
    if not issues:
        return "none"
    return ", ".join(
        ISSUE_LABELS.get(issue, issue.replace("_", " ")) for issue in issues
    )
