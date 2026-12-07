# -*- coding: utf-8 -*-
"""
Benchmark script comparing Legacy CPU, Optimized CPU (cKDTree), and CUDA GPU
backends on the bundled RinPy case studies (KRAS-SOS1 & KRAS).
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from pathlib import Path

import networkx as nx
import numpy as np

from rinpy import get_device_info
from rinpy.compute_backend import compute_laplacian_eigenmodes
from rinpy.residue_network_builder import ResidueNetworkBuilder

TESTS_DIR = Path(__file__).resolve().parent
KRAS_SOS1_DIR = TESTS_DIR / "kras_sos1_input"
KRAS_DIR = TESTS_DIR / "kras_input"


def benchmark_contact_builder(pdb_files: list[Path], backends: list[str]) -> dict[str, dict]:
    """Measure ResidueNetworkBuilder contact/affinity time per backend."""
    # Quiet verbose INFO logs during timing
    logging.getLogger().setLevel(logging.WARNING)

    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="rinpy_bench_") as tmp:
        tmp_root = Path(tmp)
        for backend in backends:
            total_time = 0.0
            total_atoms = 0
            total_edges = 0

            # Warm up CUDA once so JIT/context creation doesn't skew per-file timings
            if backend == "cuda" and pdb_files:
                warm_dir = tmp_root / "warmup"
                p_dir = warm_dir / pdb_files[0].stem
                p_dir.mkdir(parents=True, exist_ok=True)
                p_copy = p_dir / pdb_files[0].name
                shutil.copy(pdb_files[0], p_copy)
                b_warm = ResidueNetworkBuilder(
                    pdb_name=pdb_files[0].stem,
                    pdb_path=str(p_copy),
                    use_preprocess=True,
                    cutoff=4.5,
                    destination_output_path=str(warm_dir),
                    remove_hydrogen=True,
                    device="cuda",
                )
                b_warm.calculate_contact()

            for pdb in pdb_files:
                out_dir = tmp_root / backend
                p_dir = out_dir / pdb.stem
                p_dir.mkdir(parents=True, exist_ok=True)
                p_copy = p_dir / pdb.name
                shutil.copy(pdb, p_copy)

                t0 = time.perf_counter()
                builder = ResidueNetworkBuilder(
                    pdb_name=pdb.stem,
                    pdb_path=str(p_copy),
                    use_preprocess=True,
                    cutoff=4.5,
                    destination_output_path=str(out_dir),
                    remove_hydrogen=True,
                    device=backend,
                )
                builder.calculate_contact()
                total_time += time.perf_counter() - t0
                total_atoms += len(builder.ppdb.df["ATOM"])
                with open(builder.residue_edges_file_path, "r") as f:
                    total_edges += sum(1 for _ in f)

            results[backend] = {
                "total_sec": total_time,
                "avg_sec": total_time / max(1, len(pdb_files)),
                "total_atoms": total_atoms,
                "total_edges": total_edges,
            }
    return results


def benchmark_laplacian(sizes: list[int], num_modes: int = 20) -> list[dict]:
    """Compare CPU scipy.sparse eigsh vs CUDA torch.linalg.eigh across graph sizes."""
    rows = []
    has_cuda = get_device_info().cuda_available
    rng = np.random.default_rng(7)

    for n in sizes:
        g = nx.connected_watts_strogatz_graph(n, 10, 0.15, seed=7)
        for u, v in g.edges():
            g[u][v]["weight"] = float(rng.uniform(0.2, 2.5))
        lap = nx.laplacian_matrix(g).astype(float)
        k = num_modes + 1

        t0 = time.perf_counter()
        compute_laplacian_eigenmodes(lap, k=k, device="cpu")
        t_cpu = time.perf_counter() - t0

        t_gpu = None
        if has_cuda:
            # warmup
            compute_laplacian_eigenmodes(lap, k=k, device="cuda")
            t0 = time.perf_counter()
            compute_laplacian_eigenmodes(lap, k=k, device="cuda")
            t_gpu = time.perf_counter() - t0

        rows.append({"nodes": n, "cpu_sec": t_cpu, "cuda_sec": t_gpu})
    return rows


def main() -> None:
    info = get_device_info()
    print("=" * 72)
    print(f"RinPy Case Study Benchmark | Hardware: {info.label}")
    print("=" * 72)

    backends = ["legacy", "cpu"] + (["cuda"] if info.cuda_available else [])

    # 1) KRAS monomer sample (3 PDBs so legacy stays fast and clean)
    kras_pdbs = sorted(KRAS_DIR.glob("*.pdb"))[:3]
    print(f"\n[1] KRAS Monomer Case Study ({len(kras_pdbs)} PDBs from tests/kras_input)")
    kras_res = benchmark_contact_builder(kras_pdbs, backends)
    base_kras = kras_res["legacy"]["total_sec"]
    for b, stats in kras_res.items():
        speedup = base_kras / stats["total_sec"] if stats["total_sec"] > 0 else 0.0
        print(
            f"  {b:8s} | total: {stats['total_sec']:7.2f}s | avg/PDB: {stats['avg_sec']:6.2f}s "
            f"| atoms: {stats['total_atoms']:6d} | edges: {stats['total_edges']:6d} | speedup: {speedup:6.1f}x"
        )

    # 2) KRAS-SOS1 full complex ensemble (all 5 PDBs — Fast CPU vs CUDA)
    sos1_pdbs = sorted(KRAS_SOS1_DIR.glob("*.pdb"))
    fast_backends = [b for b in backends if b != "legacy"]
    print(f"\n[2] KRAS-SOS1 Complex Case Study ({len(sos1_pdbs)} PDBs — Fast CPU vs CUDA)")
    sos1_all = benchmark_contact_builder(sos1_pdbs, fast_backends)
    for b, stats in sos1_all.items():
        print(
            f"  {b:8s} | total: {stats['total_sec']:7.2f}s | avg/PDB: {stats['avg_sec']:6.2f}s "
            f"| total_atoms: {stats['total_atoms']:6d} | total_edges: {stats['total_edges']:6d}"
        )

    # 3) Laplacian Eigenmodes benchmark
    print("\n[3] Graph Laplacian Eigenmodes (k=21 smallest modes)")
    for row in benchmark_laplacian([300, 800, 1500, 2500]):
        gpu_str = f"{row['cuda_sec']:.3f}s" if row["cuda_sec"] is not None else "N/A"
        ratio = f"{row['cpu_sec'] / row['cuda_sec']:.2f}x" if row["cuda_sec"] else "N/A"
        print(
            f"  N={row['nodes']:4d} nodes | CPU eigsh: {row['cpu_sec']:.3f}s | CUDA eigh: {gpu_str:>7s} | speedup: {ratio}"
        )


if __name__ == "__main__":
    main()
