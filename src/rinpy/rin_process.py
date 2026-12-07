# -*- coding: utf-8 -*-
"""
    __author__ = 'Zehra Sarica'
    __email__ = ['sarica16@itu.edu.tr','zehraacar559@gmail.com']
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import glob
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from rinpy import log_util, logging_config
from rinpy.centrality_analyzer import CentralityAnalyzer
from rinpy.centrality_pdb_mapper import CentralityPdbMapper
from rinpy.compute_backend import (
    compute_residue_affinities_cpu,
    compute_residue_affinities_cuda_batch,
    get_device_info,
    resolve_device,
)
from rinpy.font_utils import load_fonts_once
from rinpy.hinge_analyzer import HingeAnalyzer
from rinpy.log_util import *
from rinpy.progress import ProcessCancelledError, ProgressCallback, ProgressTracker
from rinpy.quantile_analyzer import QuantileAnalyzer
from rinpy.residue_network_builder import AFFINITY, ResidueNetworkBuilder, SOURCE, TARGET
from rinpy.trajectory import Trajectory
from rinpy.utils import *

_PDB_ID_LENGTH = 4
_CLUSTER_NUMBER = 'cluster_number'
_WORKER_FONTS_INITIALIZED = False


def _analyze_single_pdb_worker(job: dict) -> dict:
    """
    Top-level worker executed inside a persistent ProcessPoolExecutor to process
    Centrality, PDB Mapping, Quantiles, and Hinge analysis for one PDB without
    spawning nested multiprocessing pools or importing CUDA/PyTorch.
    """
    global _WORKER_FONTS_INITIALIZED
    import matplotlib
    if matplotlib.get_backend() != "Agg":
        matplotlib.use("Agg")

    if not _WORKER_FONTS_INITIALIZED:
        load_fonts_once()
        _WORKER_FONTS_INITIALIZED = True

    t0 = time.perf_counter()
    pdb_name = job["pdb_name"]
    number_of_amino_acid = job["number_of_amino_acid"]
    output_path = job["output_path"]
    calculation_options = job["calculation_options"]
    actual_residue_number_map = job["actual_residue_number_map"]
    current_stage = "Centrality Analyzer"

    try:
        ca = CentralityAnalyzer(
            pdb_name=pdb_name,
            number_of_amino_acid=number_of_amino_acid,
            destination_output_path=output_path,
            calculation_options=calculation_options,
            actual_residue_number_map=actual_residue_number_map,
            device="cpu",
        )
        ca.build_network()
        ca.calculate_all_scores(use_parallel=False)

        current_stage = "Centrality PDB Mapper"
        cpm = CentralityPdbMapper(
            graph=ca.graph,
            pdb_name=pdb_name,
            destination_output_path=output_path,
            calculation_options=calculation_options,
        )
        cpm.process()

        current_stage = "Quantile Analyzer"
        ca.calculate_quantiles(use_parallel=False)

        current_stage = "Hinge Residues Analyzer"
        hc = HingeAnalyzer(
            graph=ca.graph,
            pdb_name=pdb_name,
            destination_output_path=output_path,
            actual_residue_number_map=actual_residue_number_map,
            device="cpu",
        )
        nums_cluster = None
        if _CLUSTER_NUMBER in calculation_options and calculation_options[_CLUSTER_NUMBER][IS_CHECKED]:
            nums_cluster = calculation_options[_CLUSTER_NUMBER][VALUE]
        hc.compute_hinge_residues_with_sign(num_modes=nums_cluster)

        bet_file = os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.BET.display_name)}')
        clos_file = os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.CLOS.display_name)}')
        deg_file = os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.DEG.display_name)}')

        return {
            "ok": True,
            "order_idx": job["order_idx"],
            "pdb_name": pdb_name,
            "number_of_amino_acid": number_of_amino_acid,
            "bet_file": bet_file,
            "clos_file": clos_file,
            "deg_file": deg_file,
            "elapsed_sec": time.perf_counter() - t0,
        }
    except Exception as exc:
        return {
            "ok": False,
            "order_idx": job["order_idx"],
            "pdb_name": pdb_name,
            "stage": current_stage,
            "error_type": type(exc).__name__,
            "reason": str(exc),
            "elapsed_sec": time.perf_counter() - t0,
        }


class RINProcess:
    """
        RINProcess is entry module of the RinPy package to manage the entire process step by step.

        Attributes:
        -----------
        _fonts_initialized : bool
            Class-level flag to indicate whether fonts for plotting have been initialized.

        Parameters:
        -----------
        output_path : str
            Path where the results, plots, or processed files will be saved.

        input_path : str
            Path to the input PDB files.

        pdb_ids : list of str
            List of PDB IDs to be processed.

        trajectory_file : str,
            Path to a single PDB which contains multiple PDB from a molecular dynamics (MD) trajectory file.

        stride : int, default=1
            The step size for processing frames from a PDB file which contains MD snapshots.
            For example, stride=10 means every 10th frame will be processed.

        calculation_options : dict
            A dictionary containing calculation parameters such as distance cutoffs, or other options for RIN generation.

        ligand_dict : dict
            Dictionary containing hetero atoms to be included in the generated network.

        num_workers : int,
            Number of parallel workers to use for multiprocessing computations. Default is detected from the system.
    """

    _fonts_initialized = False

    def __init__(self, output_path: str = None, input_path: str = None, pdb_ids: str = None, trajectory_file=None,
                 stride=1, calculation_options=None, ligand_dict=None, num_workers: int = None,
                 progress_callback: ProgressCallback | None = None, show_progress: bool = True,
                 cancel_event=None, device: str = "auto",
                 parallel_pdbs: int | None = None, gpu_batch_size: int = 6,
                 resume: bool = False, continue_on_error: bool = True):

        if not RINProcess._fonts_initialized:
            load_fonts_once()
            RINProcess._fonts_initialized = True

        self._validate_input_options(output_path=output_path,
                                     input_path=input_path,
                                     pdb_ids=pdb_ids,
                                     trajectory_file=trajectory_file)

        self.output_path = output_path
        self.input_path = input_path
        self.pdb_ids = pdb_ids
        self.trajectory_file = trajectory_file
        self.stride = stride
        self.ligand_dict = ligand_dict
        self.num_workers = num_workers
        self.progress_callback = progress_callback
        self.show_progress = show_progress
        self.cancel_event = cancel_event
        self.device = device
        self.resolved_device = resolve_device(device)
        self.parallel_pdbs = parallel_pdbs
        self.gpu_batch_size = max(1, int(gpu_batch_size))
        self.resume = bool(resume)
        self.continue_on_error = bool(continue_on_error)
        self.failed_pdbs: list[dict] = []
        self.resumed_pdb_ids: list[str] = []
        self.success_pdb_ids: list[str] = []
        logging.info(
            f"RINProcess compute device: requested='{self.device}' -> active='{self.resolved_device}' "
            f"({get_device_info().label}) | parallel_pdbs={self.parallel_pdbs} | "
            f"gpu_batch_size={self.gpu_batch_size} | resume={self.resume} | continue_on_error={self.continue_on_error}"
        )

        self.calculation_options = calculation_options

        if self.calculation_options is None or not isinstance(calculation_options, dict):
            self.calculation_options = self._get_default_calculation_options()

    @staticmethod
    def _validate_input_options(output_path, input_path, pdb_ids, trajectory_file):
        """Validates the input options provided. The input can be one of the following:
            input_path, pdb_ids, trajectory_file
        """
        if output_path is None:
            raise ValueError('You must provide an output path to proceed.')

        inputs_provided = sum(x is not None for x in [input_path, pdb_ids, trajectory_file])
        if inputs_provided == 0:
            raise ValueError("You must provide exactly one input: 'input_path', 'pdb_ids', or 'trajectory_file'.")
        elif inputs_provided > 1:
            raise ValueError(
                "Only one input can be provided. Please provide only one of 'input_path', 'pdb_ids', or 'trajectory_file'.")

    @staticmethod
    def _get_default_calculation_options():
        """Returns the default calculation options from the calculation_options.json file
        in the current working directory."""
        json_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), CALCULATION_OPTION_DEFAULT_JSON_PATH)
        try:
            with open(json_file_path, 'r') as json_file:
                data = json.load(json_file)
            if data is None:
                raise ValueError("Data in the JSON file is None. Please provide valid data.")
            return data
        except FileNotFoundError:
            print(f"File not found: {json_file_path}")
        except json.JSONDecodeError:
            print(f"Error decoding JSON in {json_file_path}")
        except ValueError as e:
            print(e)
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

    @staticmethod
    @log_time("Fetching PDB IDs from Protein Data Bank (RCSB)")
    def _fetch_pdb_ids(pdb_ids, output_path=None):
        """Fetches PDB IDs from the Protein Data Bank (RCSB)."""
        total_start_time = datetime.strptime(datetime.now().strftime("%H:%M:%S"), "%H:%M:%S")
        fetched_pdb_files = []
        output_path_pdb_ids = []
        for pdb_id in pdb_ids:
            if len(pdb_id) == _PDB_ID_LENGTH:
                destination_path = os.path.join(output_path, pdb_id)
                create_folder_not_exists(destination_path)
                pdb_id_file = os.path.join(str(destination_path), pdb_id + PDB_EXT)
                if not os.path.exists(pdb_id_file):
                    ppdb = PandasPdb().fetch_pdb(pdb_id)
                    write_ppdb_to_pdb_file_all(ppdb, pdb_id_file)
                    fetched_pdb_files.append(pdb_id)
                    output_path_pdb_ids.append(pdb_id_file)
                else:
                    logging.warning(f"{pdb_id} has already fetched to {pdb_id_file}.")
                    output_path_pdb_ids.append(pdb_id_file)
            else:
                logging.error(f"{pdb_id} is NOT VALID PDB ID. It must be 4 character like 4OBE!")
        if fetched_pdb_files:
            logging.info(
                f"PDB IDS: {fetched_pdb_files} have been fetched from the protein data bank and saved to the path: {output_path}")
            total_end_time = datetime.strptime(datetime.now().strftime("%H:%M:%S"), "%H:%M:%S")
            delta = total_end_time - total_start_time
            logging.info(f"Total fetch duration is {delta.total_seconds()} seconds.")

        return output_path_pdb_ids

    @log_with_stars("Residue Network Builder")
    @log_time("Residue Network Builder")
    def _process_residue_network_builder(self, pdb_name=None, pdb_path=None, use_preprocess=True,
                                         destination_output_path=None,
                                         calculation_options: dict = None) -> tuple[ResidueNetworkBuilder, bool]:
        """Process Residue Network Builder to prepare necessary input files for Residue Interaction Network."""
        het_atom_list = None

        if self.ligand_dict is not None and pdb_name is not None and pdb_name in self.ligand_dict:
            het_atom_list = self.ligand_dict[pdb_name]

        cutoff_value = DEFAULT_CUTOFF

        if CUTOFF in calculation_options:
            option = calculation_options[CUTOFF]
            if option.get(IS_CHECKED):
                cutoff_value = option[VALUE]

        rgb = ResidueNetworkBuilder(pdb_name=pdb_name,
                                    pdb_path=pdb_path,
                                    use_preprocess=use_preprocess,
                                    cutoff=cutoff_value,
                                    destination_output_path=destination_output_path,
                                    het_atom_list=het_atom_list,
                                    remove_hydrogen=calculation_options[REMOVE_HYDROGEN][IS_CHECKED],
                                    num_workers=self.num_workers,
                                    device=self.device)

        is_success = rgb.calculate_contact()

        return rgb, is_success

    @log_with_stars("Centrality Analyzer")
    @log_time("Centrality Analyzer")
    def _process_centrality_analyzer(self, pdb_name: str = None, number_of_amino_acid=None,
                                     destination_output_path=None,
                                     calculation_options=None,
                                     actual_residue_number_map=None) -> CentralityAnalyzer:
        """Process centrality analysis from the generated network based on atom-atom distance of a given PDB."""

        ca = CentralityAnalyzer(pdb_name=pdb_name,
                                number_of_amino_acid=number_of_amino_acid,
                                destination_output_path=destination_output_path,
                                calculation_options=calculation_options,
                                actual_residue_number_map=actual_residue_number_map,
                                device=self.device)
        ca.build_network()
        ca.calculate_all_scores(use_parallel=True)
        return ca

    @log_with_stars("Hinge Residues Analyzer")
    @log_time("Hinge Residues Analyzer")
    def _process_hinge_analyzer(self, graph, pdb_name, destination_output_path,
                                actual_residue_number_map, calculation_options) -> HingeAnalyzer:
        """Process hinges from the generate network."""
        hc = HingeAnalyzer(graph=graph,
                           pdb_name=pdb_name,
                           destination_output_path=destination_output_path,
                           actual_residue_number_map=actual_residue_number_map,
                           device=self.device)
        nums_cluster = None
        if _CLUSTER_NUMBER in calculation_options and calculation_options[_CLUSTER_NUMBER][IS_CHECKED]:
            nums_cluster = calculation_options[_CLUSTER_NUMBER][VALUE]
        hc.compute_hinge_residues_with_sign(num_modes=nums_cluster)
        return hc

    @log_with_stars("Centrality PDB Mapper")
    @log_time("Centrality PDB Mapper")
    def _process_centrality_pdb_mapper(self, graph=None, pdb_name: str = None, destination_output_path: str = None,
                                       calculation_options: dict = None) -> CentralityPdbMapper:
        """Process creating PDBs to visualize by mapping centrality scores into the given PDB structure."""
        cpm = CentralityPdbMapper(graph=graph, pdb_name=pdb_name, destination_output_path=destination_output_path,
                                  calculation_options=calculation_options)
        cpm.process()
        return cpm

    @log_with_stars("Quantile Analyzer")
    @log_time("Quantile Analyzer")
    def _process_quantiles(self, ca: CentralityAnalyzer = None, use_parallel: bool = False):
        """Process quantiles to calculate the quantile values for the three centrality types."""
        ca.calculate_quantiles(use_parallel=use_parallel)

    @log_time("Quantile Analyzer")
    def _process_quantile_centrality(self, high_percentage_dict=None,
                                     centrality_type: CentralityType = CentralityType.BET,
                                     destination_output_path=None) -> QuantileAnalyzer:
        """Process quantile calculations to find common residues with high centrality scores among the given PDBs"""
        qa = QuantileAnalyzer(high_percentage_dict=high_percentage_dict, centrality_type=centrality_type,
                              destination_output_path=destination_output_path)
        qa.run_analysis()

        return qa

    @log_with_stars("Processing Quantile Outputs")
    @log_time("Processing Quantile Outputs")
    def _process_quantile_output(self, bet_high_percentage_dict=None, clos_high_percentage_dict=None,
                                 deg_high_percentage_dict=None, destination_output_path=None, calculation_options=None):
        if calculation_options[CentralityType.BET.display_name][IS_CHECKED] and bet_high_percentage_dict:
            logging.info(f"bet_high_percentage_dict: {bet_high_percentage_dict}")
            self._process_quantile_centrality(high_percentage_dict=bet_high_percentage_dict,
                                              centrality_type=CentralityType.BET,
                                              destination_output_path=destination_output_path)

        if calculation_options[CentralityType.CLOS.display_name][IS_CHECKED] and clos_high_percentage_dict:
            logging.info(f"clos_high_percentage_dict: {clos_high_percentage_dict}")
            self._process_quantile_centrality(high_percentage_dict=clos_high_percentage_dict,
                                              centrality_type=CentralityType.CLOS,
                                              destination_output_path=destination_output_path)
        if calculation_options[CentralityType.DEG.display_name][IS_CHECKED] and deg_high_percentage_dict:
            logging.info(f"deg_high_percentage_dict: {deg_high_percentage_dict}")
            self._process_quantile_centrality(high_percentage_dict=deg_high_percentage_dict,
                                              centrality_type=CentralityType.DEG,
                                              destination_output_path=destination_output_path)

    @log_time("Extracting PDB IDs to be processed.")
    def _extract_output_path_pdb_ids(self, output_path, input_path, pdb_ids, trajectory_file) -> list:
        """Extracts PDB IDs from the given input option."""
        output_path_pdb_ids = []
        if input_path is not None and input_path != "":
            logging.info(f"input_path: {input_path}")
            input_pdb_files = [pdb for pdb in glob.glob(os.path.join(input_path, "*.pdb"))]
            for input_pdb in input_pdb_files:
                input_pdb_path = Path(input_pdb)
                pdb_code = input_pdb_path.stem
                destination_path = os.path.join(output_path, pdb_code)
                create_folder_not_exists(destination_path)
                dest_pdb_file = os.path.join(destination_path, input_pdb_path.name)
                if not (self.resume and os.path.exists(dest_pdb_file)):
                    shutil.copy(input_pdb, destination_path)
                output_path_pdb_ids.append(dest_pdb_file)
        elif pdb_ids is not None and pdb_ids:
            logging.info(f"fetch_pdb_ids: {self.pdb_ids}")
            fetch_pdb_ids = [x.strip() for x in self.pdb_ids.split(',')]
            output_path_pdb_ids = self._fetch_pdb_ids(fetch_pdb_ids, output_path)
        elif trajectory_file is not None and trajectory_file != "":
            logging.info(f"trajectory_file: {trajectory_file}")
            trajectory = Trajectory(input_trajectory_file=self.trajectory_file, output_path=output_path,
                                    stride=self.stride)
            output_path_pdb_ids = trajectory.parse_to_pdb()
        else:
            logging.warning(f"There is no proper input selection to be processed! Please check your input!")
            raise Exception("Please Select Only One Input Option!!!")

        return output_path_pdb_ids

    @staticmethod
    def _is_pdb_completed(output_path: str, pdb_name: str, calculation_options: dict) -> tuple[bool, int]:
        """
        Check whether a PDB already has complete, non-empty outputs in `output_path/pdb_name`.
        Returns (is_completed, residue_count).
        """
        pdb_dir = Path(output_path) / pdb_name
        if not pdb_dir.is_dir():
            return False, 0

        edges_file = pdb_dir / f"{pdb_name}_{RESIDUE_EDGES_FILE}"
        coords_file = pdb_dir / f"{pdb_name}_{RESIDUE_AVERAGE_COORDINATES_FILE}"
        eigenvectors_file = pdb_dir / "hinge_modes" / f"{pdb_name}_eigenvectors{CSV_EXT}"
        graphmls = list(pdb_dir.glob(f"{pdb_name}_*_network.graphml"))

        required = [edges_file, coords_file, eigenvectors_file]
        for ctype in (CentralityType.BET, CentralityType.CLOS, CentralityType.DEG):
            opt = calculation_options.get(ctype.display_name, {})
            if opt.get(IS_CHECKED):
                required.append(pdb_dir / f"{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=ctype.display_name)}")

        if not graphmls or not all(p.is_file() and p.stat().st_size > 0 for p in required):
            return False, 0

        try:
            with coords_file.open("r", encoding="utf-8", errors="ignore") as f:
                residue_count = sum(1 for line in f if line.strip())
        except OSError:
            return False, 0
        return True, residue_count

    @staticmethod
    def _write_failed_pdbs_report(output_path: str, failed_pdbs: list[dict]) -> Path | None:
        """Write failed/skipped PDB diagnostics to `failed_pdbs_report.csv` if any failed."""
        report_path = Path(output_path) / "failed_pdbs_report.csv"
        if not failed_pdbs:
            if report_path.exists():
                try:
                    report_path.unlink()
                except OSError:
                    pass
            return None

        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["pdb_name", "stage", "error_type", "reason"])
            writer.writeheader()
            for entry in failed_pdbs:
                writer.writerow(entry)

        logging.warning(f"Failed PDB diagnostics saved to: {report_path} ({len(failed_pdbs)} PDB(s))")
        for entry in failed_pdbs:
            logging.warning(
                f"  [FAILED] {entry['pdb_name']} | stage={entry['stage']} | "
                f"{entry['error_type']}: {entry['reason']}"
            )
        return report_path

    @staticmethod
    @log_with_stars("Process Summary")
    def _print_summary(not_processed_pdb_ids, output_path, success_pdb_ids, total_amino_acids_map,
                       total_start_time, resumed_pdb_ids=None, failed_pdbs=None):
        resumed_pdb_ids = resumed_pdb_ids or []
        failed_pdbs = failed_pdbs or []
        total_pdb_ids = len(success_pdb_ids) + len(not_processed_pdb_ids)
        logging.info(
            f"PDB processing summary: "
            f"{len(success_pdb_ids)} out of {total_pdb_ids} PDB structures succeeded "
            f"({len(resumed_pdb_ids)} resumed from existing outputs); "
            f"{len(not_processed_pdb_ids)} structures were skipped or failed."
        )
        if not_processed_pdb_ids:
            logging.info(
                f"{len(not_processed_pdb_ids)} PDB structures were not processed: "
                f"{', '.join(not_processed_pdb_ids)}"
            )
        if failed_pdbs:
            RINProcess._write_failed_pdbs_report(output_path, failed_pdbs)
        logging.info(
            f"Total PDBs: {len(total_amino_acids_map)}, Total amino acids: {sum(total_amino_acids_map.values())}")
        total_end_time = datetime.strptime(datetime.now().strftime("%H:%M:%S"), "%H:%M:%S")
        delta = total_end_time - total_start_time
        total_seconds = int(delta.total_seconds())
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        logging.info(f"Total elapsed duration is {delta.total_seconds()} seconds ({hours}h {minutes}m {seconds}s).")
        logging_config.save_logs(output_dir=output_path)

    def _resolve_parallel_pdbs(self, total_pdbs: int) -> int:
        """Determine how many PDB structures to analyze concurrently in Stage 2."""
        if total_pdbs <= 1 or self.resolved_device == "legacy":
            return 1
        if self.parallel_pdbs is not None:
            return max(1, min(int(self.parallel_pdbs), total_pdbs))
        cpu_cores = os.cpu_count() or 2
        return max(1, min(6, max(1, cpu_cores // 2), total_pdbs))

    def _run_batched_parallel_pipeline(
        self,
        output_path_pdb_ids: list,
        output_path: str,
        effective_parallel_pdbs: int,
        total_start_time,
    ) -> bool:
        """
        Two-stage hybrid pipeline for multi-PDB ensembles:
          Stage 1: Batched CUDA GPU (or fast CPU cKDTree) contact/affinity construction
                   in the main process (single CUDA context, zero VRAM duplication).
          Stage 2: Persistent ProcessPoolExecutor analyzing `effective_parallel_pdbs`
                   structures concurrently without nested per-PDB multiprocessing pools.
        """
        total_pdbs = len(output_path_pdb_ids)
        stages_per_pdb = 2  # Stage 1: Network Builder (batched), Stage 2: Full Analysis
        tracker = ProgressTracker(
            module="RINProcess",
            total_items=total_pdbs,
            stages_per_item=stages_per_pdb,
            progress_callback=self.progress_callback,
            show_progress=self.show_progress,
            cancel_event=self.cancel_event,
        )
        tracker.start(total_items=total_pdbs, stages_per_item=stages_per_pdb)

        cutoff_value = DEFAULT_CUTOFF
        if CUTOFF in self.calculation_options:
            option = self.calculation_options[CUTOFF]
            if option.get(IS_CHECKED):
                cutoff_value = option[VALUE]

        ready_jobs: list[dict] = []
        completed_results: list[dict] = []
        not_processed_pdb_ids: list[str] = []
        failed_pdbs: list[dict] = []
        resumed_pdb_ids: list[str] = []

        # Filter out already-completed PDBs when resume=True
        pending_entries: list[tuple[int, str]] = []
        for order_idx, pdb_file_path in enumerate(output_path_pdb_ids):
            pdb_name = Path(str(pdb_file_path)).stem
            if self.resume:
                is_done, res_count = self._is_pdb_completed(output_path, pdb_name, self.calculation_options)
                if is_done:
                    resumed_pdb_ids.append(pdb_name)
                    completed_results.append(
                        {
                            "order_idx": order_idx,
                            "pdb_name": pdb_name,
                            "number_of_amino_acid": res_count,
                            "bet_file": os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.BET.display_name)}'),
                            "clos_file": os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.CLOS.display_name)}'),
                            "deg_file": os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.DEG.display_name)}'),
                            "elapsed_sec": 0.0,
                        }
                    )
                    logging.info(f"[RESUME] Skipping already completed PDB: {pdb_name}")
                    tracker.update(
                        current_item=order_idx + 1,
                        item_name=pdb_name.upper(),
                        stage="Resumed (already completed)",
                        stage_index=stages_per_pdb,
                        total_stages=stages_per_pdb,
                        advance=stages_per_pdb,
                    )
                    continue
            pending_entries.append((order_idx, pdb_file_path))

        try:
            # --- Stage 1: Batched Residue Network Building (single GPU context) ---
            stage1_t0 = time.perf_counter()
            batch_size = self.gpu_batch_size if self.resolved_device == "cuda" else max(1, effective_parallel_pdbs)
            stage1_label = (
                f"Batched CUDA Network Builder (batch={batch_size})"
                if self.resolved_device == "cuda"
                else "CPU cKDTree Network Builder"
            )
            logging.info(
                f"Stage 1: Building residue networks for {len(pending_entries)} pending PDBs "
                f"({len(resumed_pdb_ids)} resumed, device={self.resolved_device}, batch_size={batch_size})..."
            )

            for batch_start in range(0, len(pending_entries), batch_size):
                tracker.check_cancelled()
                batch_slice = pending_entries[batch_start:batch_start + batch_size]
                builders: list[tuple[int, str, ResidueNetworkBuilder]] = []
                batch_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

                for order_idx, pdb_file_path in batch_slice:
                    pdb_name = Path(str(pdb_file_path)).stem
                    het_atom_list = (
                        self.ligand_dict[pdb_name]
                        if self.ligand_dict is not None and pdb_name in self.ligand_dict
                        else None
                    )
                    try:
                        rgb = ResidueNetworkBuilder(
                            pdb_name=pdb_name,
                            pdb_path=pdb_file_path,
                            use_preprocess=True,
                            cutoff=cutoff_value,
                            destination_output_path=output_path,
                            het_atom_list=het_atom_list,
                            remove_hydrogen=self.calculation_options[REMOVE_HYDROGEN][IS_CHECKED],
                            num_workers=self.num_workers,
                            device=self.device,
                        )
                        all_coords, all_res_idx, atom_counts_arr, _, _ = rgb.prepare_contact_data()
                        builders.append((order_idx, pdb_name, rgb))
                        batch_arrays.append((all_coords, all_res_idx, atom_counts_arr))
                    except Exception as exc:
                        if not self.continue_on_error:
                            raise
                        logging.error(f"[FAILED] {pdb_name} during Residue Network Builder: {exc}")
                        not_processed_pdb_ids.append(pdb_name)
                        failed_pdbs.append(
                            {
                                "pdb_name": pdb_name,
                                "stage": "Residue Network Builder",
                                "error_type": type(exc).__name__,
                                "reason": str(exc),
                            }
                        )
                        tracker.update(
                            current_item=order_idx + 1,
                            item_name=pdb_name.upper(),
                            stage="Failed (skipped)",
                            stage_index=stages_per_pdb,
                            total_stages=stages_per_pdb,
                            advance=stages_per_pdb,
                        )

                if not builders:
                    continue

                aff_t0 = time.perf_counter()
                if self.resolved_device == "cuda":
                    try:
                        batch_edges = compute_residue_affinities_cuda_batch(
                            batch_items=batch_arrays,
                            cutoff=cutoff_value,
                            source_key=SOURCE,
                            target_key=TARGET,
                            affinity_key=AFFINITY,
                        )
                    except Exception as exc:
                        logging.warning(f"Batched CUDA affinity failed ({exc}); falling back to CPU cKDTree.")
                        batch_edges = [
                            compute_residue_affinities_cpu(
                                coords=c,
                                atom_res_idx=r,
                                atom_counts_per_res=cnt,
                                cutoff=cutoff_value,
                                source_key=SOURCE,
                                target_key=TARGET,
                                affinity_key=AFFINITY,
                            )
                            for c, r, cnt in batch_arrays
                        ]
                else:
                    batch_edges = [
                        compute_residue_affinities_cpu(
                            coords=c,
                            atom_res_idx=r,
                            atom_counts_per_res=cnt,
                            cutoff=cutoff_value,
                            source_key=SOURCE,
                            target_key=TARGET,
                            affinity_key=AFFINITY,
                        )
                        for c, r, cnt in batch_arrays
                    ]
                aff_elapsed = time.perf_counter() - aff_t0
                logging.info(
                    f"Batched CALCULATE AFFINITY ({len(builders)} PDBs, {self.resolved_device}): "
                    f"{aff_elapsed:.2f} seconds"
                )

                for (order_idx, pdb_name, rgb), edges in zip(builders, batch_edges):
                    is_success = rgb.save_edges(edges)
                    if not is_success:
                        msg = f"No residue-residue interactions detected within cutoff (<= {rgb.cutoff} A)."
                        logging.warning(f"{pdb_name}: {msg} Skipped.")
                        not_processed_pdb_ids.append(pdb_name)
                        failed_pdbs.append(
                            {
                                "pdb_name": pdb_name,
                                "stage": "Residue Network Builder",
                                "error_type": "NoContactsError",
                                "reason": msg,
                            }
                        )
                        tracker.update(
                            current_item=order_idx + 1,
                            item_name=pdb_name.upper(),
                            stage="Skipped (no contacts)",
                            stage_index=stages_per_pdb,
                            total_stages=stages_per_pdb,
                            advance=stages_per_pdb,
                        )
                        continue

                    ready_jobs.append(
                        {
                            "order_idx": order_idx,
                            "pdb_name": pdb_name,
                            "number_of_amino_acid": rgb.get_number_of_amino_acid(),
                            "output_path": output_path,
                            "calculation_options": self.calculation_options,
                            "actual_residue_number_map": rgb.get_actual_residue_number_map(),
                        }
                    )
                    tracker.update(
                        current_item=order_idx + 1,
                        item_name=pdb_name.upper(),
                        stage=stage1_label,
                        stage_index=1,
                        total_stages=stages_per_pdb,
                        advance=1,
                    )

            logging.info(
                f"Stage 1 (All Residue Networks) Duration: {time.perf_counter() - stage1_t0:.2f} seconds "
                f"({len(ready_jobs)}/{len(pending_entries)} ready)"
            )

            # --- Stage 2: Persistent ProcessPoolExecutor over PDBs ---
            stage2_t0 = time.perf_counter()
            logging.info(
                f"Stage 2: Analyzing {len(ready_jobs)} PDBs across {effective_parallel_pdbs} parallel workers..."
            )

            if ready_jobs:
                with ProcessPoolExecutor(max_workers=effective_parallel_pdbs) as executor:
                    futures = {executor.submit(_analyze_single_pdb_worker, job): job for job in ready_jobs}
                    done_count = len(resumed_pdb_ids)
                    try:
                        for fut in as_completed(futures):
                            tracker.check_cancelled()
                            job = futures[fut]
                            pdb_name = job["pdb_name"]
                            try:
                                res = fut.result()
                                if not res.get("ok", True):
                                    if not self.continue_on_error:
                                        for pending in futures:
                                            pending.cancel()
                                        raise RuntimeError(f"{pdb_name} ({res['error_type']}): {res['reason']}")
                                    done_count += 1
                                    logging.error(
                                        f"[FAILED] {pdb_name} during {res['stage']} ({res['error_type']}): {res['reason']}"
                                    )
                                    not_processed_pdb_ids.append(pdb_name)
                                    failed_pdbs.append(
                                        {
                                            "pdb_name": pdb_name,
                                            "stage": res["stage"],
                                            "error_type": res["error_type"],
                                            "reason": res["reason"],
                                        }
                                    )
                                    tracker.update(
                                        current_item=done_count,
                                        item_name=pdb_name.upper(),
                                        stage="Failed (skipped)",
                                        stage_index=2,
                                        total_stages=stages_per_pdb,
                                        advance=1,
                                    )
                                    continue

                                completed_results.append(res)
                                done_count += 1
                                logging.info(
                                    f"Completed {res['pdb_name'].upper()} ({done_count}/{total_pdbs}) "
                                    f"in {res['elapsed_sec']:.2f}s"
                                )
                                tracker.update(
                                    current_item=done_count,
                                    item_name=res["pdb_name"].upper(),
                                    stage=f"Finished PDB ({effective_parallel_pdbs}x parallel)",
                                    stage_index=2,
                                    total_stages=stages_per_pdb,
                                    advance=1,
                                )
                            except Exception as exc:
                                if not self.continue_on_error:
                                    for pending in futures:
                                        pending.cancel()
                                    raise
                                done_count += 1
                                logging.error(f"[FAILED] {pdb_name} during analysis: {exc}")
                                not_processed_pdb_ids.append(pdb_name)
                                failed_pdbs.append(
                                    {
                                        "pdb_name": pdb_name,
                                        "stage": "Network / Hinge Analysis",
                                        "error_type": type(exc).__name__,
                                        "reason": str(exc),
                                    }
                                )
                                tracker.update(
                                    current_item=done_count,
                                    item_name=pdb_name.upper(),
                                    stage="Failed (skipped)",
                                    stage_index=2,
                                    total_stages=stages_per_pdb,
                                    advance=1,
                                )
                    except ProcessCancelledError:
                        for pending in futures:
                            pending.cancel()
                        raise

            logging.info(f"Stage 2 (Parallel PDB Analysis) Duration: {time.perf_counter() - stage2_t0:.2f} seconds")

            # Preserve exact deterministic input order for ensemble quantile aggregation
            completed_results.sort(key=lambda r: r["order_idx"])
            bet_high_percentage_dict = {r["pdb_name"]: r["bet_file"] for r in completed_results}
            clos_high_percentage_dict = {r["pdb_name"]: r["clos_file"] for r in completed_results}
            deg_high_percentage_dict = {r["pdb_name"]: r["deg_file"] for r in completed_results}
            total_amino_acids_map = {r["pdb_name"]: r["number_of_amino_acid"] for r in completed_results}
            success_pdb_ids = [r["pdb_name"] for r in completed_results]

            self.success_pdb_ids = success_pdb_ids
            self.resumed_pdb_ids = resumed_pdb_ids
            self.failed_pdbs = failed_pdbs

            if len(success_pdb_ids) > 1:
                tracker.update(
                    current_item=total_pdbs,
                    item_name="Ensemble",
                    stage="Processing Quantile Outputs",
                    stage_index=stages_per_pdb,
                    total_stages=stages_per_pdb,
                    advance=0,
                )
                self._process_quantile_output(
                    bet_high_percentage_dict=bet_high_percentage_dict,
                    clos_high_percentage_dict=clos_high_percentage_dict,
                    deg_high_percentage_dict=deg_high_percentage_dict,
                    destination_output_path=output_path,
                    calculation_options=self.calculation_options,
                )

            self._print_summary(
                not_processed_pdb_ids,
                output_path,
                success_pdb_ids,
                total_amino_acids_map,
                total_start_time,
                resumed_pdb_ids=resumed_pdb_ids,
                failed_pdbs=failed_pdbs,
            )
            tracker.finish(
                message=f"Completed ({len(success_pdb_ids)}/{total_pdbs} PDBs, {len(failed_pdbs)} failed)"
            )
        finally:
            tracker.close()

        return True

    @log_with_stars("[RINProcess] Module")
    @log_time("RIN Process")
    def start_process(self) -> bool:
        # clear the debug.log file before starting the processes.
        logging_config.clear_logs()
        output_path = self.output_path
        logging.info(f"output_path: {output_path}")

        output_path_pdb_ids = self._extract_output_path_pdb_ids(output_path=output_path,
                                                                input_path=self.input_path,
                                                                pdb_ids=self.pdb_ids,
                                                                trajectory_file=self.trajectory_file)
        bet_high_percentage_dict = {}
        clos_high_percentage_dict = {}
        deg_high_percentage_dict = {}
        total_amino_acids_map = {}
        success_pdb_ids = []
        not_processed_pdb_ids = []
        failed_pdbs = []
        resumed_pdb_ids = []
        self.failed_pdbs = []
        self.resumed_pdb_ids = []
        self.success_pdb_ids = []

        if output_path_pdb_ids:
            logging.info(f"Processing PDB files: {output_path_pdb_ids}")
            total_start_time = datetime.strptime(datetime.now().strftime("%H:%M:%S"), "%H:%M:%S")
            total_pdbs = len(output_path_pdb_ids)
            effective_parallel_pdbs = self._resolve_parallel_pdbs(total_pdbs)

            if effective_parallel_pdbs > 1:
                return self._run_batched_parallel_pipeline(
                    output_path_pdb_ids=output_path_pdb_ids,
                    output_path=output_path,
                    effective_parallel_pdbs=effective_parallel_pdbs,
                    total_start_time=total_start_time,
                )

            stages_per_pdb = 5
            tracker = ProgressTracker(
                module="RINProcess",
                total_items=total_pdbs,
                stages_per_item=stages_per_pdb,
                progress_callback=self.progress_callback,
                show_progress=self.show_progress,
                cancel_event=self.cancel_event,
            )
            tracker.start(total_items=total_pdbs, stages_per_item=stages_per_pdb)
            try:
                for pdb_idx, pdb_file_path in enumerate(output_path_pdb_ids, start=1):
                    tracker.check_cancelled()
                    pdb_name = Path(str(pdb_file_path)).stem

                    if self.resume:
                        is_done, res_count = self._is_pdb_completed(output_path, pdb_name, self.calculation_options)
                        if is_done:
                            resumed_pdb_ids.append(pdb_name)
                            total_amino_acids_map[pdb_name] = res_count
                            bet_high_percentage_dict[pdb_name] = os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.BET.display_name)}')
                            clos_high_percentage_dict[pdb_name] = os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.CLOS.display_name)}')
                            deg_high_percentage_dict[pdb_name] = os.path.join(output_path, pdb_name, f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.DEG.display_name)}')
                            success_pdb_ids.append(pdb_name)
                            logging.info(f"[RESUME] Skipping already completed PDB: {pdb_name}")
                            tracker.update(
                                current_item=pdb_idx,
                                item_name=pdb_name.upper(),
                                stage="Resumed (already completed)",
                                stage_index=stages_per_pdb,
                                total_stages=stages_per_pdb,
                                advance=stages_per_pdb,
                            )
                            continue

                    start_time = datetime.strptime(datetime.now().strftime("%H:%M:%S"), "%H:%M:%S")
                    completed_stages = 0
                    current_stage = "Residue Network Builder"

                    log_util.log_star_message(pdb_name.upper())
                    logging.info(f'Start time: {start_time.time()}')

                    try:
                        tracker.update(
                            current_item=pdb_idx,
                            item_name=pdb_name.upper(),
                            stage=current_stage,
                            stage_index=1,
                            total_stages=stages_per_pdb,
                            advance=0,
                        )
                        residue_network_builder, is_success = self._process_residue_network_builder(pdb_name=pdb_name,
                                                                                                    pdb_path=pdb_file_path,
                                                                                                    use_preprocess=True,
                                                                                                    destination_output_path=output_path,
                                                                                                    calculation_options=self.calculation_options)

                        if not is_success:
                            msg = f"No residue-residue interactions detected within cutoff (<= {residue_network_builder.cutoff} A)."
                            logging.warning(f"{pdb_name}: {msg}")
                            not_processed_pdb_ids.append(pdb_name)
                            failed_pdbs.append(
                                {
                                    "pdb_name": pdb_name,
                                    "stage": current_stage,
                                    "error_type": "NoContactsError",
                                    "reason": msg,
                                }
                            )
                            tracker.update(
                                current_item=pdb_idx,
                                item_name=pdb_name.upper(),
                                stage="Skipped (no contacts)",
                                stage_index=stages_per_pdb,
                                total_stages=stages_per_pdb,
                                advance=stages_per_pdb,
                            )
                            continue

                        number_of_amino_acid = residue_network_builder.get_number_of_amino_acid()

                        current_stage = "Centrality Analyzer"
                        tracker.update(
                            current_item=pdb_idx,
                            item_name=pdb_name.upper(),
                            stage=current_stage,
                            stage_index=2,
                            total_stages=stages_per_pdb,
                            advance=1,
                        )
                        completed_stages = 1
                        ca = self._process_centrality_analyzer(pdb_name=pdb_name,
                                                               number_of_amino_acid=number_of_amino_acid,
                                                               destination_output_path=output_path,
                                                               calculation_options=self.calculation_options,
                                                               actual_residue_number_map=residue_network_builder.get_actual_residue_number_map())

                        current_stage = "Centrality PDB Mapper"
                        tracker.update(
                            current_item=pdb_idx,
                            item_name=pdb_name.upper(),
                            stage=current_stage,
                            stage_index=3,
                            total_stages=stages_per_pdb,
                            advance=1,
                        )
                        completed_stages = 2
                        cpm = self._process_centrality_pdb_mapper(graph=ca.graph,
                                                                  pdb_name=pdb_name,
                                                                  destination_output_path=output_path,
                                                                  calculation_options=self.calculation_options)

                        current_stage = "Quantile Analyzer"
                        tracker.update(
                            current_item=pdb_idx,
                            item_name=pdb_name.upper(),
                            stage=current_stage,
                            stage_index=4,
                            total_stages=stages_per_pdb,
                            advance=1,
                        )
                        completed_stages = 3
                        self._process_quantiles(ca=ca, use_parallel=(self.resolved_device == "legacy"))

                        current_stage = "Hinge Residues Analyzer"
                        tracker.update(
                            current_item=pdb_idx,
                            item_name=pdb_name.upper(),
                            stage=current_stage,
                            stage_index=5,
                            total_stages=stages_per_pdb,
                            advance=1,
                        )
                        completed_stages = 4
                        hc = self._process_hinge_analyzer(graph=ca.graph,
                                                          pdb_name=pdb_name,
                                                          destination_output_path=output_path,
                                                          actual_residue_number_map=residue_network_builder.get_actual_residue_number_map(),
                                                          calculation_options=self.calculation_options)

                        bet_high_percentage_filename = f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.BET.display_name)}'
                        clos_high_percentage_filename = f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.CLOS.display_name)}'
                        deg_high_percentage_filename = f'{pdb_name}_{HIGH_PERCENTAGE_TEMPLATE.format(type=CentralityType.DEG.display_name)}'

                        bet_high_percentage_dict[pdb_name] = os.path.join(output_path, pdb_name, bet_high_percentage_filename)
                        clos_high_percentage_dict[pdb_name] = os.path.join(output_path, pdb_name, clos_high_percentage_filename)
                        deg_high_percentage_dict[pdb_name] = os.path.join(output_path, pdb_name, deg_high_percentage_filename)
                        total_amino_acids_map[pdb_name] = number_of_amino_acid

                        tracker.update(
                            current_item=pdb_idx,
                            item_name=pdb_name.upper(),
                            stage="Finished PDB",
                            stage_index=stages_per_pdb,
                            total_stages=stages_per_pdb,
                            advance=1,
                        )

                        end_time = datetime.strptime(datetime.now().strftime("%H:%M:%S"), "%H:%M:%S")
                        logging.info(f'End time: {end_time.time()}')
                        delta = end_time - start_time
                        logging.info(f"Elapsed duration for {pdb_name.upper()} is {delta.total_seconds()} seconds")
                        log_util.log_star_message(pdb_name.upper())
                        success_pdb_ids.append(pdb_name)
                    except ProcessCancelledError:
                        raise
                    except Exception as exc:
                        if not self.continue_on_error:
                            raise
                        logging.error(f"[FAILED] {pdb_name} during {current_stage}: {exc}")
                        not_processed_pdb_ids.append(pdb_name)
                        failed_pdbs.append(
                            {
                                "pdb_name": pdb_name,
                                "stage": current_stage,
                                "error_type": type(exc).__name__,
                                "reason": str(exc),
                            }
                        )
                        remaining_units = max(0, stages_per_pdb - completed_stages)
                        tracker.update(
                            current_item=pdb_idx,
                            item_name=pdb_name.upper(),
                            stage="Failed (skipped)",
                            stage_index=stages_per_pdb,
                            total_stages=stages_per_pdb,
                            advance=remaining_units,
                        )

                self.success_pdb_ids = success_pdb_ids
                self.resumed_pdb_ids = resumed_pdb_ids
                self.failed_pdbs = failed_pdbs

                if len(success_pdb_ids) > 1:
                    tracker.update(
                        current_item=total_pdbs,
                        item_name="Ensemble",
                        stage="Processing Quantile Outputs",
                        stage_index=stages_per_pdb,
                        total_stages=stages_per_pdb,
                        advance=0,
                    )
                    self._process_quantile_output(bet_high_percentage_dict=bet_high_percentage_dict,
                                                  clos_high_percentage_dict=clos_high_percentage_dict,
                                                  deg_high_percentage_dict=deg_high_percentage_dict,
                                                  destination_output_path=output_path,
                                                  calculation_options=self.calculation_options)

                self._print_summary(not_processed_pdb_ids, output_path, success_pdb_ids, total_amino_acids_map,
                                    total_start_time, resumed_pdb_ids=resumed_pdb_ids, failed_pdbs=failed_pdbs)
                tracker.finish(
                    message=f"Completed ({len(success_pdb_ids)}/{total_pdbs} PDBs, {len(failed_pdbs)} failed)"
                )
            finally:
                tracker.close()

            return True
        else:
            logging.warning(f"There is no PDB file to be processed! Please check your input!")
            raise Exception("NO PDB FILES TO BE PROCESSED!")


def _load_dict_file(file_path: Path):
    if not file_path.exists():
        print(f"Warning: ligand_dict file not found at '{file_path}'. Skipping.")
        return None
    try:
        with file_path.open('r') as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return None


def build_parser():
    parser = argparse.ArgumentParser(
        description="RinPy: Residue Interaction Network construction and analysis from protein structures and trajectories."
    )
    parser.add_argument("--output_path",
                        type=str,
                        help="Specify output path which will store the results.",
                        required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input_path",
        type=str,
        help="Specify the path of PDB files which will be analyzed."
    )
    group.add_argument(
        "--pdb_ids",
        type=str,
        help="Load a PDB file from the Protein Data Bank via its unique 4-letter ID, e.g., '6epl, 6epm, 6epn'"
    )
    group.add_argument(
        "--trajectory_file",
        type=str,
        help="Specify the trajectory file to be analyzed."
    )
    parser.add_argument("--stride",
                        type=int,
                        required=False,
                        help="Parsing the trajectory file every this stride number.",
                        default=1)
    parser.add_argument("--calculation_option_file",
                        type=Path,
                        required=True,
                        help="Required: Path to JSON file containing the calculation options in the dictionary.",
                        default=None)
    parser.add_argument("--ligand_dict_file",
                        type=Path,
                        required=False,
                        help="Optional: Path to JSON file containing the ligand dictionary.",
                        default=None)
    parser.add_argument("--num_workers",
                        type=int,
                        default=None,
                        help="Number of CPU worker processes to use (default: use all detected CPU cores.)")
    parser.add_argument("--no-progress",
                        action="store_true",
                        help="Disable terminal progress bar output.")
    parser.add_argument("--device",
                        type=str,
                        choices=["auto", "cpu", "cuda", "legacy"],
                        default="auto",
                        help="Compute backend: 'auto' (CUDA GPU if available), 'cpu' (fast cKDTree), 'cuda', or 'legacy'.")
    parser.add_argument("--parallel_pdbs",
                        type=int,
                        default=None,
                        help="Number of PDB structures to analyze concurrently (default: auto, up to 6).")
    parser.add_argument("--gpu_batch_size",
                        type=int,
                        default=6,
                        help="Number of PDB structures batched together on CUDA GPU for contact calculation (default: 6).")
    parser.add_argument("--resume",
                        action="store_true",
                        help="Skip PDB structures that already have completed outputs in --output_path.")
    parser.add_argument("--stop-on-error",
                        action="store_true",
                        help="Abort the run immediately if any PDB fails instead of logging it to failed_pdbs_report.csv and continuing.")
    args = parser.parse_args()
    return args


def main():
    args = build_parser()

    ligand_dict = None

    if args and args.ligand_dict_file is not None:
        ligand_dict = _load_dict_file(args.ligand_dict_file)

    calculation_options = _load_dict_file(args.calculation_option_file)

    rin = RINProcess(input_path=args.input_path,
                     output_path=args.output_path,
                     pdb_ids=args.pdb_ids,
                     ligand_dict=ligand_dict,
                     calculation_options=calculation_options,
                     trajectory_file=args.trajectory_file,
                     stride=args.stride,
                     num_workers=args.num_workers,
                     show_progress=not args.no_progress,
                     device=args.device,
                     parallel_pdbs=args.parallel_pdbs,
                     gpu_batch_size=args.gpu_batch_size,
                     resume=args.resume,
                     continue_on_error=not args.stop_on_error)

    rin.start_process()


if __name__ == '__main__':
    main()
