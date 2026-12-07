# -*- coding: utf-8 -*-
"""
Compute backend abstraction for RinPy (CPU cKDTree, NVIDIA CUDA GPU via PyTorch,
and optional nx-cugraph support with automatic graceful fallback).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import trunc
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh

VALID_DEVICES = ("auto", "cpu", "cuda", "legacy")


@dataclass(frozen=True)
class DeviceInfo:
    """Summary of available compute hardware for logging and GUI display."""

    cuda_available: bool
    device_name: str
    total_vram_mb: int
    compute_capability: Optional[tuple[int, int]]
    torch_installed: bool
    cugraph_available: bool
    error: Optional[str] = None

    @property
    def label(self) -> str:
        if self.cuda_available:
            vram_gb = self.total_vram_mb / 1024.0
            cap = f"sm_{self.compute_capability[0]}{self.compute_capability[1]}" if self.compute_capability else ""
            return f"CUDA GPU: {self.device_name} ({vram_gb:.1f} GB VRAM, {cap})"
        return "CPU only (CUDA unavailable)"


_CACHED_DEVICE_INFO: Optional[DeviceInfo] = None


def _check_cugraph() -> bool:
    try:
        import nx_cugraph  # noqa: F401
        return True
    except Exception:
        return False


def get_device_info(force_refresh: bool = False) -> DeviceInfo:
    """Detect PyTorch CUDA GPU capability with a live kernel smoke test."""
    global _CACHED_DEVICE_INFO
    if _CACHED_DEVICE_INFO is not None and not force_refresh:
        return _CACHED_DEVICE_INFO

    cugraph_ok = _check_cugraph()

    try:
        import torch
    except ImportError:
        _CACHED_DEVICE_INFO = DeviceInfo(
            cuda_available=False,
            device_name="CPU",
            total_vram_mb=0,
            compute_capability=None,
            torch_installed=False,
            cugraph_available=cugraph_ok,
            error="PyTorch is not installed.",
        )
        return _CACHED_DEVICE_INFO

    if not torch.cuda.is_available():
        _CACHED_DEVICE_INFO = DeviceInfo(
            cuda_available=False,
            device_name="CPU",
            total_vram_mb=0,
            compute_capability=None,
            torch_installed=True,
            cugraph_available=cugraph_ok,
            error="No CUDA-capable GPU detected by PyTorch.",
        )
        return _CACHED_DEVICE_INFO

    try:
        props = torch.cuda.get_device_properties(0)
        # Smoke test: ensures the GPU architecture (e.g., older Maxwell GTX 960)
        # actually has compatible kernels in the installed PyTorch wheel.
        _probe = torch.zeros(4, 3, dtype=torch.float32, device="cuda")
        _ = torch.cdist(_probe, _probe).sum().item()
        del _probe

        _CACHED_DEVICE_INFO = DeviceInfo(
            cuda_available=True,
            device_name=props.name,
            total_vram_mb=int(props.total_memory // (1024 * 1024)),
            compute_capability=(int(props.major), int(props.minor)),
            torch_installed=True,
            cugraph_available=cugraph_ok,
        )
    except Exception as exc:
        logging.warning(f"CUDA GPU detected but kernel smoke test failed; falling back to CPU. Reason: {exc}")
        _CACHED_DEVICE_INFO = DeviceInfo(
            cuda_available=False,
            device_name="CPU",
            total_vram_mb=0,
            compute_capability=None,
            torch_installed=True,
            cugraph_available=cugraph_ok,
            error=str(exc),
        )

    return _CACHED_DEVICE_INFO


def resolve_device(requested: Optional[str] = "auto") -> str:
    """
    Resolve requested device string ('auto', 'cpu', 'cuda', 'legacy') into an
    active backend mode ('cpu', 'cuda', or 'legacy').
    """
    req = (requested or "auto").strip().lower()
    if req == "gpu":
        req = "cuda"
    if req not in VALID_DEVICES:
        raise ValueError(f"Unsupported device '{requested}'. Expected one of {VALID_DEVICES}.")

    if req == "legacy":
        return "legacy"
    if req == "cpu":
        return "cpu"

    info = get_device_info()
    if info.cuda_available:
        return "cuda"

    if req == "cuda":
        logging.warning(
            f"CUDA GPU was requested, but is unavailable ({info.error}). Falling back to optimized CPU backend."
        )
    return "cpu"


def _format_affinity_edges(
    res_u: np.ndarray,
    res_v: np.ndarray,
    atom_counts_per_res: np.ndarray,
    num_residues: int,
    source_key: str,
    target_key: str,
    affinity_key: str,
) -> list[dict]:
    """Aggregate residue-pair contact counts into sorted RinPy edge dicts."""
    if len(res_u) == 0:
        return []

    # Canonicalize undirected residue pairs so r1 < r2 (0-based)
    r1 = np.minimum(res_u, res_v)
    r2 = np.maximum(res_u, res_v)

    pair_keys = r1.astype(np.int64) * np.int64(num_residues) + r2.astype(np.int64)
    unique_keys, contact_counts = np.unique(pair_keys, return_counts=True)

    src_idx = (unique_keys // num_residues).astype(np.int64)
    tgt_idx = (unique_keys % num_residues).astype(np.int64)

    sqrt_counts = np.sqrt(atom_counts_per_res.astype(np.float64))
    affinities = contact_counts.astype(np.float64) / (sqrt_counts[src_idx] * sqrt_counts[tgt_idx])

    # Match exact truncation semantics of original ResidueNetworkBuilder:
    # trunc(affinity * 1e8) / 1e8
    edges: list[dict] = []
    for i_val, j_val, aff in zip(src_idx.tolist(), tgt_idx.tolist(), affinities.tolist()):
        edges.append(
            {
                source_key: i_val + 1,
                target_key: j_val + 1,
                affinity_key: trunc(aff * 1e8) / 1e8,
            }
        )
    return edges


def compute_residue_affinities_cpu(
    coords: np.ndarray,
    atom_res_idx: np.ndarray,
    atom_counts_per_res: np.ndarray,
    cutoff: float,
    source_key: str = "source",
    target_key: str = "target",
    affinity_key: str = "affinity",
) -> list[dict]:
    """
    Fast O(N log N) CPU residue contact & affinity computation using scipy.spatial.cKDTree.
    Produces exact float64-identical results to pairwise Euclidean distance checks.
    """
    coords64 = np.ascontiguousarray(coords, dtype=np.float64)
    if coords64.shape[0] == 0:
        return []

    tree = cKDTree(coords64)
    # Slight epsilon avoids missing boundary points due to KD-tree rounding;
    # exact float64 norm check immediately below preserves exact <= cutoff semantics.
    pairs = tree.query_pairs(r=float(cutoff) + 1e-9, output_type="ndarray")
    if pairs.shape[0] == 0:
        return []

    u = pairs[:, 0]
    v = pairs[:, 1]
    res_u = atom_res_idx[u]
    res_v = atom_res_idx[v]

    diff_res_mask = res_u != res_v
    if not np.any(diff_res_mask):
        return []

    u = u[diff_res_mask]
    v = v[diff_res_mask]
    res_u = res_u[diff_res_mask]
    res_v = res_v[diff_res_mask]

    dists = np.linalg.norm(coords64[u] - coords64[v], axis=1)
    within = dists <= float(cutoff)
    if not np.any(within):
        return []

    return _format_affinity_edges(
        res_u=res_u[within],
        res_v=res_v[within],
        atom_counts_per_res=atom_counts_per_res,
        num_residues=len(atom_counts_per_res),
        source_key=source_key,
        target_key=target_key,
        affinity_key=affinity_key,
    )


def compute_residue_affinities_cuda(
    coords: np.ndarray,
    atom_res_idx: np.ndarray,
    atom_counts_per_res: np.ndarray,
    cutoff: float,
    source_key: str = "source",
    target_key: str = "target",
    affinity_key: str = "affinity",
    tile_size: Optional[int] = None,
) -> list[dict]:
    """
    VRAM-safe tiled CUDA GPU residue contact & affinity calculation using PyTorch.
    Uses fast float32 shifted-coordinate tiling for candidate detection and exact
    float64 verification on sparse candidate pairs so results match CPU float64 exactly.
    """
    import torch

    coords64 = np.ascontiguousarray(coords, dtype=np.float64)
    n_atoms = coords64.shape[0]
    if n_atoms == 0:
        return []

    # Choose tile size conservatively so peak VRAM stays well under 256 MB
    # (safe for 4 GB RTX 3050 Ti and 2 GB GTX 960).
    if tile_size is None:
        info = get_device_info()
        if info.total_vram_mb >= 6144:
            tile_size = 4096
        elif info.total_vram_mb >= 3072:
            tile_size = 3072
        else:
            tile_size = 2048

    # Center coordinates before casting to float32 to preserve maximum mantissa precision.
    origin = coords64.mean(axis=0, keepdims=True)
    coords32_shifted = np.ascontiguousarray(coords64 - origin, dtype=np.float32)

    device = torch.device("cuda")
    # Small cushion in float32 screening; exact float64 filter runs on candidates.
    screen_cutoff = float(cutoff) + 1e-3

    cand_u_chunks: list[np.ndarray] = []
    cand_v_chunks: list[np.ndarray] = []

    with torch.no_grad():
        pts = torch.from_numpy(coords32_shifted).to(device=device, non_blocking=False)
        res_t = torch.from_numpy(np.ascontiguousarray(atom_res_idx, dtype=np.int32)).to(device=device)

        for r0 in range(0, n_atoms, tile_size):
            r1 = min(n_atoms, r0 + tile_size)
            blk_r = pts[r0:r1]
            res_r = res_t[r0:r1]

            for c0 in range(r0, n_atoms, tile_size):
                c1 = min(n_atoms, c0 + tile_size)
                blk_c = pts[c0:c1]
                res_c = res_t[c0:c1]

                dists = torch.cdist(blk_r, blk_c, compute_mode="donot_use_mm_for_euclid_dist")
                mask = (dists <= screen_cutoff) & (res_r[:, None] != res_c[None, :])

                if r0 == c0:
                    # Keep strictly upper triangle on diagonal tiles
                    tri_mask = torch.triu(
                        torch.ones((r1 - r0, c1 - c0), dtype=torch.bool, device=device),
                        diagonal=1,
                    )
                    mask &= tri_mask

                idx = torch.nonzero(mask, as_tuple=False)
                if idx.numel() > 0:
                    cand_u_chunks.append((idx[:, 0] + r0).cpu().numpy())
                    cand_v_chunks.append((idx[:, 1] + c0).cpu().numpy())

        del pts, res_t

    if not cand_u_chunks:
        return []

    u = np.concatenate(cand_u_chunks)
    v = np.concatenate(cand_v_chunks)

    # Exact float64 distance verification on the sparse candidate pairs (~0.1% of pairs)
    exact_dists = np.linalg.norm(coords64[u] - coords64[v], axis=1)
    within = exact_dists <= float(cutoff)
    if not np.any(within):
        return []

    return _format_affinity_edges(
        res_u=atom_res_idx[u[within]],
        res_v=atom_res_idx[v[within]],
        atom_counts_per_res=atom_counts_per_res,
        num_residues=len(atom_counts_per_res),
        source_key=source_key,
        target_key=target_key,
        affinity_key=affinity_key,
    )


def compute_residue_affinities_cuda_batch(
    batch_items: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    cutoff: float,
    source_key: str = "source",
    target_key: str = "target",
    affinity_key: str = "affinity",
) -> list[list[dict]]:
    """
    Batched CUDA GPU residue contact & affinity computation for multiple PDB structures
    simultaneously in a single CUDA context using padded 3D `torch.cdist(B, M, 3)`.

    Each element of `batch_items` is `(coords, atom_res_idx, atom_counts_per_res)`.
    Automatically falls back to per-structure tiled CUDA if a batch exceeds safe VRAM
    limits (protecting 4 GB RTX 3050 Ti and 2 GB GTX 960 GPUs from OOM).
    """
    if not batch_items:
        return []
    if len(batch_items) == 1:
        coords, res_idx, counts = batch_items[0]
        return [
            compute_residue_affinities_cuda(
                coords=coords,
                atom_res_idx=res_idx,
                atom_counts_per_res=counts,
                cutoff=cutoff,
                source_key=source_key,
                target_key=target_key,
                affinity_key=affinity_key,
            )
        ]

    import torch

    n_batch = len(batch_items)
    coords64_list = [np.ascontiguousarray(c, dtype=np.float64) for c, _, _ in batch_items]
    atom_lens = [c.shape[0] for c in coords64_list]
    max_atoms = max(atom_lens) if atom_lens else 0
    if max_atoms == 0:
        return [[] for _ in batch_items]

    # Estimate peak VRAM for (B, M, M) float32 distance tensor + bool masks (~8 bytes/elem)
    info = get_device_info()
    est_mb = (n_batch * max_atoms * max_atoms * 8) / (1024 * 1024)
    vram_budget_mb = min(512.0, max(160.0, info.total_vram_mb * 0.25))

    if max_atoms > 4096 or est_mb > vram_budget_mb:
        logging.info(
            f"Batched GPU tensor ({n_batch}x{max_atoms}x{max_atoms}, ~{est_mb:.0f} MB) exceeds "
            f"safe VRAM budget ({vram_budget_mb:.0f} MB); using tiled CUDA per structure."
        )
        return [
            compute_residue_affinities_cuda(
                coords=c64,
                atom_res_idx=res_idx,
                atom_counts_per_res=counts,
                cutoff=cutoff,
                source_key=source_key,
                target_key=target_key,
                affinity_key=affinity_key,
            )
            for c64, (_, res_idx, counts) in zip(coords64_list, batch_items)
        ]

    # Build padded shifted float32 coordinate tensor (B, M, 3), residue indices (B, M), valid mask (B, M)
    padded_coords = np.zeros((n_batch, max_atoms, 3), dtype=np.float32)
    padded_res = np.full((n_batch, max_atoms), -1, dtype=np.int32)
    padded_valid = np.zeros((n_batch, max_atoms), dtype=np.bool_)

    for b, (c64, (_, res_idx, _)) in enumerate(zip(coords64_list, batch_items)):
        n = c64.shape[0]
        if n == 0:
            continue
        origin = c64.mean(axis=0, keepdims=True)
        padded_coords[b, :n, :] = (c64 - origin).astype(np.float32)
        padded_res[b, :n] = np.asarray(res_idx, dtype=np.int32)
        padded_valid[b, :n] = True

    device = torch.device("cuda")
    screen_cutoff = float(cutoff) + 1e-3

    with torch.no_grad():
        pts = torch.from_numpy(padded_coords).to(device=device)
        res_t = torch.from_numpy(padded_res).to(device=device)
        valid_t = torch.from_numpy(padded_valid).to(device=device)

        dists = torch.cdist(pts, pts, compute_mode="donot_use_mm_for_euclid_dist")
        tri_mask = torch.triu(
            torch.ones((max_atoms, max_atoms), dtype=torch.bool, device=device),
            diagonal=1,
        )
        mask = (
            (dists <= screen_cutoff)
            & (res_t[:, :, None] != res_t[:, None, :])
            & valid_t[:, :, None]
            & valid_t[:, None, :]
            & tri_mask[None, :, :]
        )

        nz = torch.nonzero(mask, as_tuple=False).cpu().numpy()
        del pts, res_t, valid_t, dists, tri_mask, mask

    # Partition candidate pairs back per structure and run exact float64 cutoff verification
    results: list[list[dict]] = []
    if nz.shape[0] == 0:
        return [[] for _ in batch_items]

    batch_ids = nz[:, 0]
    u_all = nz[:, 1]
    v_all = nz[:, 2]

    # nz is sorted lexicographically by (b, u, v) from torch.nonzero
    split_starts = np.searchsorted(batch_ids, np.arange(n_batch), side="left")
    split_ends = np.searchsorted(batch_ids, np.arange(n_batch), side="right")

    for b in range(n_batch):
        s, e = int(split_starts[b]), int(split_ends[b])
        if s >= e:
            results.append([])
            continue
        c64 = coords64_list[b]
        _, res_idx, counts = batch_items[b]
        u = u_all[s:e]
        v = v_all[s:e]

        exact_dists = np.linalg.norm(c64[u] - c64[v], axis=1)
        within = exact_dists <= float(cutoff)
        if not np.any(within):
            results.append([])
            continue

        results.append(
            _format_affinity_edges(
                res_u=res_idx[u[within]],
                res_v=res_idx[v[within]],
                atom_counts_per_res=counts,
                num_residues=len(counts),
                source_key=source_key,
                target_key=target_key,
                affinity_key=affinity_key,
            )
        )

    return results


def compute_laplacian_eigenmodes(
    laplacian,
    k: int,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the smallest `k` eigenvalues and eigenvectors of a symmetric graph Laplacian.

    Benchmark note: For sparse protein RIN Laplacians where only `k << N` modes are
    needed, CPU sparse Lanczos (`scipy.sparse.linalg.eigsh`) outperforms dense float64
    GPU `torch.linalg.eigh` on consumer GPUs (which have 1:64 FP64 throughput).
    Therefore, `'auto'` uses sparse CPU `eigsh`, while explicit `'cuda'` runs on GPU
    when matrix size fits comfortably within VRAM.
    """
    req = (device or "auto").strip().lower()
    use_gpu = req in ("cuda", "gpu") and get_device_info().cuda_available
    n = laplacian.shape[0]

    if use_gpu and n >= 120:
        try:
            import torch

            info = get_device_info()
            # Dense float64 matrix + solver workspace (~4x matrix size)
            estimated_mb = (n * n * 8 * 4) / (1024 * 1024)
            vram_limit_mb = max(256.0, info.total_vram_mb * 0.45)

            if estimated_mb <= vram_limit_mb:
                dense_np = laplacian.toarray().astype(np.float64, copy=False)
                with torch.no_grad():
                    mat = torch.from_numpy(dense_np).to(device="cuda", dtype=torch.float64)
                    eigvals, eigvecs = torch.linalg.eigh(mat)
                    out_vals = eigvals[:k].cpu().numpy()
                    out_vecs = eigvecs[:, :k].cpu().numpy()
                    del mat, eigvals, eigvecs
                return out_vals, out_vecs
            else:
                logging.info(
                    f"Laplacian matrix ({n}x{n}, est. {estimated_mb:.0f} MB) exceeds safe GPU VRAM budget "
                    f"({vram_limit_mb:.0f} MB); using sparse CPU eigsh."
                )
        except Exception as exc:
            logging.warning(f"GPU Laplacian eigensolver failed ({exc}); falling back to sparse CPU eigsh.")

    eigen_values, eigen_vectors = eigsh(laplacian, k=k, which="SM")
    idx = np.argsort(eigen_values)
    return eigen_values[idx], eigen_vectors[:, idx]
