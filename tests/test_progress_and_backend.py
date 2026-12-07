# -*- coding: utf-8 -*-
"""
Unit & parity tests for RinPy progress tracking and CPU/CUDA compute backends
using the bundled KRAS / KRAS-SOS1 case study structures.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from rinpy import (
    ProcessCancelledError,
    ProgressEvent,
    RINProcess,
    get_device_info,
    resolve_device,
)
from rinpy.compute_backend import compute_laplacian_eigenmodes
from rinpy.residue_network_builder import ResidueNetworkBuilder

TESTS_DIR = Path(__file__).resolve().parent
KRAS_INPUT_DIR = TESTS_DIR / "kras_input"
KRAS_SOS1_INPUT_DIR = TESTS_DIR / "kras_sos1_input"


def _read_edges_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, names=["source", "target", "affinity"])


def test_residue_affinity_parity_legacy_vs_cpu_and_cuda(tmp_path: Path):
    """Ensure fast CPU (cKDTree) and CUDA GPU produce exact identical edges to legacy CPU."""
    sample_pdb = KRAS_INPUT_DIR / "3GFT.pdb"
    assert sample_pdb.exists(), f"Missing case study file: {sample_pdb}"

    edge_dfs: dict[str, pd.DataFrame] = {}
    backends = ["legacy", "cpu"]
    if get_device_info().cuda_available:
        backends.append("cuda")

    for backend in backends:
        out_dir = tmp_path / f"out_{backend}"
        pdb_dir = out_dir / "3GFT"
        pdb_dir.mkdir(parents=True, exist_ok=True)
        pdb_copy = pdb_dir / "3GFT.pdb"
        shutil.copy(sample_pdb, pdb_copy)

        builder = ResidueNetworkBuilder(
            pdb_name="3GFT",
            pdb_path=str(pdb_copy),
            use_preprocess=True,
            cutoff=4.5,
            destination_output_path=str(out_dir),
            remove_hydrogen=True,
            device=backend,
        )
        ok = builder.calculate_contact()
        assert ok is True
        edge_dfs[backend] = _read_edges_csv(Path(builder.residue_edges_file_path))

    legacy_df = edge_dfs["legacy"]
    for backend in [b for b in backends if b != "legacy"]:
        other_df = edge_dfs[backend]
        assert len(other_df) == len(legacy_df), f"Edge count mismatch for {backend}"
        assert (other_df["source"].values == legacy_df["source"].values).all()
        assert (other_df["target"].values == legacy_df["target"].values).all()
        np.testing.assert_allclose(
            other_df["affinity"].values,
            legacy_df["affinity"].values,
            rtol=0.0,
            atol=1e-8,
            err_msg=f"Affinity mismatch for {backend}",
        )


def test_large_complex_cpu_vs_cuda_parity(tmp_path: Path):
    """Verify exact CPU vs CUDA parity on a larger KRAS-SOS1 complex (~10k atoms)."""
    if not get_device_info().cuda_available:
        pytest.skip("CUDA GPU not available on this host")

    sample_pdb = KRAS_SOS1_INPUT_DIR / "6epl.pdb"
    assert sample_pdb.exists(), f"Missing case study file: {sample_pdb}"

    results = {}
    for backend in ("cpu", "cuda"):
        out_dir = tmp_path / f"sos1_{backend}"
        pdb_dir = out_dir / "6epl"
        pdb_dir.mkdir(parents=True, exist_ok=True)
        pdb_copy = pdb_dir / "6epl.pdb"
        shutil.copy(sample_pdb, pdb_copy)

        builder = ResidueNetworkBuilder(
            pdb_name="6epl",
            pdb_path=str(pdb_copy),
            use_preprocess=True,
            cutoff=4.5,
            destination_output_path=str(out_dir),
            remove_hydrogen=True,
            device=backend,
        )
        assert builder.calculate_contact() is True
        results[backend] = _read_edges_csv(Path(builder.residue_edges_file_path))

    assert len(results["cpu"]) == len(results["cuda"])
    assert (results["cpu"]["source"].values == results["cuda"]["source"].values).all()
    assert (results["cpu"]["target"].values == results["cuda"]["target"].values).all()
    np.testing.assert_allclose(
        results["cpu"]["affinity"].values,
        results["cuda"]["affinity"].values,
        rtol=0.0,
        atol=1e-8,
    )


def test_laplacian_eigenmodes_cpu_vs_cuda():
    """Verify GPU Laplacian eigenvalue computation matches SciPy sparse eigsh."""
    if not get_device_info().cuda_available:
        pytest.skip("CUDA GPU not available on this host")

    rng = np.random.default_rng(42)
    g = nx.connected_watts_strogatz_graph(250, 8, 0.25, seed=42)
    for u, v in g.edges():
        g[u][v]["weight"] = float(rng.uniform(0.2, 3.0))

    lap = nx.laplacian_matrix(g).astype(float)
    vals_cpu, _ = compute_laplacian_eigenmodes(lap, k=10, device="cpu")
    vals_gpu, _ = compute_laplacian_eigenmodes(lap, k=10, device="cuda")

    np.testing.assert_allclose(vals_gpu, vals_cpu, rtol=1e-7, atol=1e-9)


def test_progress_callback_and_cancel_event(tmp_path: Path):
    """Verify RINProcess emits monotonic ProgressEvents and respects cancel_event."""
    in_dir = tmp_path / "mini_in"
    in_dir.mkdir()
    for name in ("3GFT.pdb", "4DSN.pdb"):
        shutil.copy(KRAS_INPUT_DIR / name, in_dir / name)

    calc_opts = {
        "remove_hydrogen": {"is_checked": True, "value": 0},
        "betweenness": {"is_checked": True, "value": 5},
        "closeness": {"is_checked": False, "value": 10},
        "degree": {"is_checked": True, "value": 10},
        "cluster_number": {"is_checked": True, "value": 2},
        "cutoff": {"is_checked": True, "value": 4.5},
    }

    events: list[ProgressEvent] = []
    out_dir = tmp_path / "mini_out"
    rin = RINProcess(
        input_path=str(in_dir),
        output_path=str(out_dir),
        calculation_options=calc_opts,
        progress_callback=events.append,
        show_progress=False,
        device="auto",
    )
    assert rin.start_process() is True
    assert len(events) >= 4
    assert events[0].total_items == 2
    assert events[-1].overall_fraction == pytest.approx(1.0)
    fractions = [e.overall_fraction for e in events]
    assert fractions == sorted(fractions)

    # Verify deterministic parallel + batched CUDA output matches serial CPU output
    out_serial = tmp_path / "mini_out_serial"
    rin_serial = RINProcess(
        input_path=str(in_dir),
        output_path=str(out_serial),
        calculation_options=calc_opts,
        show_progress=False,
        device="cpu",
        parallel_pdbs=1,
    )
    assert rin_serial.start_process() is True
    for name in ("3GFT", "4DSN"):
        e_par = _read_edges_csv(out_dir / name / f"{name}_residue_edges.csv")
        e_ser = _read_edges_csv(out_serial / name / f"{name}_residue_edges.csv")
        assert len(e_par) == len(e_ser)
        assert (e_par["source"].values == e_ser["source"].values).all()
        assert (e_par["target"].values == e_ser["target"].values).all()
        np.testing.assert_allclose(e_par["affinity"].values, e_ser["affinity"].values, atol=1e-8)

    assert (out_dir / "frequency_betweenness_high_percentage.csv").read_bytes() == (
        out_serial / "frequency_betweenness_high_percentage.csv"
    ).read_bytes()

    # Test cancellation mid-run
    cancel_evt = threading.Event()

    def _cancel_after_first(evt: ProgressEvent):
        if evt.stage_index >= 1:
            cancel_evt.set()

    rin_cancel = RINProcess(
        input_path=str(in_dir),
        output_path=str(tmp_path / "mini_cancel"),
        calculation_options=calc_opts,
        progress_callback=_cancel_after_first,
        show_progress=False,
        cancel_event=cancel_evt,
        device="cpu",
    )
    with pytest.raises(ProcessCancelledError):
        rin_cancel.start_process()


def test_resolve_device_validation():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("legacy") == "legacy"
    assert resolve_device("auto") in ("cpu", "cuda")
    with pytest.raises(ValueError):
        resolve_device("invalid_backend")
