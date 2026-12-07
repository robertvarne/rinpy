# -*- coding: utf-8 -*-
"""
Open-source PySide6 GUI for RinPy with real-time progress bar (PDB counter,
stage tracking, ETA, cancellation) and CPU/CUDA GPU compute backend selection.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QAction, QDesktopServices, QFont, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QUrl

from rinpy import (
    NetworkComparator,
    ProcessCancelledError,
    ProgressEvent,
    RINProcess,
    __version__,
    get_device_info,
)
from rinpy.network_comparator import parse_residue_pairs


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def parse_hetatms_from_pdb(pdb_path: Path) -> list[tuple[str, int, str, str]]:
    """Fast lightweight parser for unique HETATM residue tuples (chain, resnum, resname, insertion)."""
    seen: set[tuple[str, int, str, str]] = set()
    ordered: list[tuple[str, int, str, str]] = []
    try:
        with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.startswith("HETATM"):
                    continue
                if len(line) < 27:
                    continue
                res_name = line[17:20].strip()
                chain_id = line[21:22].strip()
                res_num_str = line[22:26].strip()
                insertion = line[26:27].strip()
                try:
                    res_num = int(res_num_str)
                except ValueError:
                    continue
                key = (chain_id, res_num, res_name, insertion)
                if key not in seen:
                    seen.add(key)
                    ordered.append(key)
    except OSError:
        return []
    return ordered


class _QtLogSignaler(QObject):
    log_message = Signal(str)


class QtLogHandler(logging.Handler):
    """Thread-safe logging handler that forwards log records to a Qt signal."""

    def __init__(self, signaler: _QtLogSignaler):
        super().__init__()
        self._signaler = signaler
        self.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s - %(message)s", datefmt="%H:%M:%S")
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._signaler.log_message.emit(msg)
        except Exception:
            pass


class RINWorker(QThread):
    """Background worker thread for executing RINProcess or NetworkComparator."""

    progress_updated = Signal(object)  # ProgressEvent
    finished_ok = Signal(str, bool)  # (summary_message, has_failed_pdbs)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(self, mode: str, kwargs: dict, cancel_event: threading.Event):
        super().__init__()
        self.mode = mode
        self.kwargs = kwargs
        self.cancel_event = cancel_event

    def _on_progress(self, event: ProgressEvent) -> None:
        self.progress_updated.emit(event)

    def run(self) -> None:
        try:
            if self.mode == "rin":
                rin = RINProcess(
                    **self.kwargs,
                    progress_callback=self._on_progress,
                    show_progress=False,
                    cancel_event=self.cancel_event,
                )
                rin.start_process()
                n_ok = len(rin.success_pdb_ids)
                n_resumed = len(rin.resumed_pdb_ids)
                n_fail = len(rin.failed_pdbs)
                msg = f"RIN processing finished: {n_ok} succeeded"
                if n_resumed > 0:
                    msg += f" ({n_resumed} resumed)"
                if n_fail > 0:
                    preview_lines = [
                        f"  - {e['pdb_name']} ({e['error_type']}): {e['reason']}"
                        for e in rin.failed_pdbs[:8]
                    ]
                    if n_fail > 8:
                        preview_lines.append(f"  ... (+{n_fail - 8} more)")
                    report_file = Path(self.kwargs["output_path"]) / "failed_pdbs_report.csv"
                    msg += (
                        f", {n_fail} failed/skipped.\n\n"
                        f"Failed PDBs:\n" + "\n".join(preview_lines) + "\n\n"
                        f"Full report saved to:\n{report_file}"
                    )
                else:
                    msg += " with 0 errors."
                self.finished_ok.emit(msg, n_fail > 0)
            elif self.mode == "compare":
                num_modes = self.kwargs.pop("num_modes", 20)
                comparator = NetworkComparator(
                    **self.kwargs,
                    progress_callback=self._on_progress,
                    show_progress=False,
                    cancel_event=self.cancel_event,
                )
                comparator.run(num_modes=num_modes)
                self.finished_ok.emit("Network comparison completed successfully.", False)
            else:
                raise ValueError(f"Unknown worker mode: {self.mode}")
        except ProcessCancelledError as exc:
            self.cancelled.emit(str(exc))
        except Exception as exc:
            logging.exception("RinPy GUI worker failed")
            self.failed.emit(str(exc))


class RinPyMainWindow(QMainWindow):
    """Main desktop window for RinPy GUI."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"RinPy v{__version__} — Residue Interaction Network (Open-Source GUI)")
        self.resize(1080, 780)

        self._hetatm_cache: dict[str, list[tuple[str, int, str, str]]] = {}
        self._selected_hetatms: dict[str, set[tuple[str, int, str, str]]] = {}
        self._current_pdb_stem: Optional[str] = None
        self._last_output_path: Optional[str] = None
        self._worker: Optional[RINWorker] = None
        self._cancel_event: Optional[threading.Event] = None

        self._load_app_icon()
        self._build_menu()
        self._build_ui()
        self._attach_log_handler()
        self._refresh_device_status()

    def _load_app_icon(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        icon_path = repo_root / "assets" / "RinPy_128x128.png"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

    def _build_menu(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("&File")
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        help_menu = menu_bar.addMenu("&Help")
        manual_action = QAction("User Manual", self)
        manual_action.triggered.connect(self._open_user_manual)
        help_menu.addAction(manual_action)

        about_action = QAction("About RinPy", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(10)

        # Top hardware banner
        hw_bar = QHBoxLayout()
        self.hw_badge_label = QLabel("Detecting compute hardware...")
        self.hw_badge_label.setStyleSheet(
            "padding: 6px 10px; border-radius: 4px; background-color: #eef4ff; "
            "color: #1e3a8a; font-weight: bold;"
        )
        hw_bar.addWidget(self.hw_badge_label, stretch=1)

        device_label = QLabel("Compute Device:")
        device_label.setStyleSheet("font-weight: bold;")
        hw_bar.addWidget(device_label)

        self.device_combo = QComboBox()
        self.device_combo.addItem("Auto (CUDA GPU if available)", "auto")
        self.device_combo.addItem("CUDA GPU (PyTorch)", "cuda")
        self.device_combo.addItem("CPU (Fast cKDTree)", "cpu")
        self.device_combo.addItem("CPU (Legacy Multiprocessing)", "legacy")
        self.device_combo.setMinimumWidth(220)
        hw_bar.addWidget(self.device_combo)
        root_layout.addLayout(hw_bar)

        # Main mode tabs: RIN Process vs Network Comparator
        self.mode_tabs = QTabWidget()
        self.mode_tabs.addTab(self._build_rin_process_tab(), "RIN Process")
        self.mode_tabs.addTab(self._build_comparator_tab(), "Network Comparator")
        root_layout.addWidget(self.mode_tabs, stretch=3)

        # Progress & Status section
        status_group = QGroupBox("Progress & Status")
        status_layout = QVBoxLayout(status_group)

        progress_header = QHBoxLayout()
        self.progress_pdb_label = QLabel("Ready — waiting to start.")
        self.progress_pdb_label.setStyleSheet("font-weight: bold; color: #111827;")
        progress_header.addWidget(self.progress_pdb_label, stretch=1)

        self.progress_time_label = QLabel("Elapsed: 00:00  |  ETA: --:--")
        self.progress_time_label.setStyleSheet("color: #374151;")
        progress_header.addWidget(self.progress_time_label)
        status_layout.addLayout(progress_header)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setMinimumHeight(22)
        status_layout.addWidget(self.progress_bar)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 9))
        self.log_view.setMaximumBlockCount(4000)
        status_layout.addWidget(self.log_view, stretch=1)

        root_layout.addWidget(status_group, stretch=2)

        # Action buttons
        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Processing")
        self.start_btn.setMinimumHeight(34)
        self.start_btn.setStyleSheet(
            "QPushButton { background-color: #16a34a; color: white; font-weight: bold; "
            "padding: 6px 18px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #9ca3af; }"
        )
        self.start_btn.clicked.connect(self._on_start_clicked)
        btn_row.addWidget(self.start_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setMinimumHeight(34)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setStyleSheet(
            "QPushButton { background-color: #dc2626; color: white; font-weight: bold; "
            "padding: 6px 16px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #d1d5db; color: #6b7280; }"
        )
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        btn_row.addWidget(self.cancel_btn)

        btn_row.addStretch(1)

        self.open_output_btn = QPushButton("Open Output Folder")
        self.open_output_btn.clicked.connect(self._on_open_output_folder)
        btn_row.addWidget(self.open_output_btn)

        self.clear_log_btn = QPushButton("Clear Log")
        self.clear_log_btn.clicked.connect(self.log_view.clear)
        btn_row.addWidget(self.clear_log_btn)

        self.save_log_btn = QPushButton("Save Log to File")
        self.save_log_btn.clicked.connect(self._on_save_log)
        btn_row.addWidget(self.save_log_btn)

        root_layout.addLayout(btn_row)

    def _build_rin_process_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Input source tabs (matching official GUI Manual Section 3)
        self.input_tabs = QTabWidget()

        # 1) PDB Files folder
        pdb_files_w = QWidget()
        pdb_files_l = QHBoxLayout(pdb_files_w)
        pdb_files_l.addWidget(QLabel("Input Folder:"))
        self.input_folder_edit = QLineEdit()
        self.input_folder_edit.setPlaceholderText("Select folder containing .pdb files...")
        pdb_files_l.addWidget(self.input_folder_edit, stretch=1)
        browse_in_btn = QPushButton("Browse")
        browse_in_btn.clicked.connect(self._browse_input_folder)
        pdb_files_l.addWidget(browse_in_btn)
        self.input_tabs.addTab(pdb_files_w, "PDB Files")

        # 2) PDB IDs
        pdb_ids_w = QWidget()
        pdb_ids_l = QHBoxLayout(pdb_ids_w)
        pdb_ids_l.addWidget(QLabel("PDB IDs (comma-separated):"))
        self.pdb_ids_edit = QLineEdit()
        self.pdb_ids_edit.setPlaceholderText("e.g., 3GFT, 4OBE, 4DSN")
        pdb_ids_l.addWidget(self.pdb_ids_edit, stretch=1)
        self.input_tabs.addTab(pdb_ids_w, "PDB IDs")

        # 3) MD Trajectory Snapshot
        traj_w = QWidget()
        traj_l = QHBoxLayout(traj_w)
        traj_l.addWidget(QLabel("Snapshot PDB File:"))
        self.traj_file_edit = QLineEdit()
        self.traj_file_edit.setPlaceholderText("Select multi-frame MD snapshot .pdb file...")
        traj_l.addWidget(self.traj_file_edit, stretch=1)
        browse_traj_btn = QPushButton("Browse")
        browse_traj_btn.clicked.connect(self._browse_traj_file)
        traj_l.addWidget(browse_traj_btn)
        self.input_tabs.addTab(traj_w, "Snapshot (MD Trajectory)")

        layout.addWidget(self.input_tabs)

        # Shared Output folder row
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output Folder:"))
        self.output_folder_edit = QLineEdit()
        self.output_folder_edit.setPlaceholderText("Select output directory for RIN results...")
        out_row.addWidget(self.output_folder_edit, stretch=1)
        browse_out_btn = QPushButton("Browse")
        browse_out_btn.clicked.connect(lambda: self._browse_dir(self.output_folder_edit))
        out_row.addWidget(browse_out_btn)
        layout.addLayout(out_row)

        # Middle splitter: Configuration + Hetatm Selection
        splitter = QSplitter(Qt.Horizontal)

        # Configuration group
        config_group = QGroupBox("Configuration Parameters")
        form = QFormLayout(config_group)

        self.remove_h_cb = QCheckBox("Remove Hydrogen Atoms")
        self.remove_h_cb.setChecked(True)
        form.addRow(self.remove_h_cb)

        self.cutoff_cb = QCheckBox("Cut-off (Å):")
        self.cutoff_cb.setChecked(True)
        self.cutoff_spin = QDoubleSpinBox()
        self.cutoff_spin.setRange(1.0, 20.0)
        self.cutoff_spin.setSingleStep(0.5)
        self.cutoff_spin.setValue(4.5)
        form.addRow(self.cutoff_cb, self.cutoff_spin)

        self.bet_cb = QCheckBox("Betweenness Percentile (%):")
        self.bet_cb.setChecked(True)
        self.bet_spin = QSpinBox()
        self.bet_spin.setRange(1, 100)
        self.bet_spin.setValue(5)
        form.addRow(self.bet_cb, self.bet_spin)

        self.clos_cb = QCheckBox("Closeness Percentile (%):")
        self.clos_cb.setChecked(True)
        self.clos_spin = QSpinBox()
        self.clos_spin.setRange(1, 100)
        self.clos_spin.setValue(100)
        form.addRow(self.clos_cb, self.clos_spin)

        self.deg_cb = QCheckBox("Degree Percentile (%):")
        self.deg_cb.setChecked(True)
        self.deg_spin = QSpinBox()
        self.deg_spin.setRange(1, 100)
        self.deg_spin.setValue(100)
        form.addRow(self.deg_cb, self.deg_spin)

        self.cluster_cb = QCheckBox("Cluster / Laplacian Modes:")
        self.cluster_cb.setChecked(True)
        self.cluster_spin = QSpinBox()
        self.cluster_spin.setRange(1, 50)
        self.cluster_spin.setValue(3)
        form.addRow(self.cluster_cb, self.cluster_spin)

        self.stride_spin = QSpinBox()
        self.stride_spin.setRange(1, 10000)
        self.stride_spin.setValue(1)
        form.addRow(QLabel("Trajectory Stride:"), self.stride_spin)

        self.parallel_pdbs_spin = QSpinBox()
        self.parallel_pdbs_spin.setRange(1, max(1, os.cpu_count() or 8))
        self.parallel_pdbs_spin.setValue(min(6, max(1, (os.cpu_count() or 2) // 2)))
        self.parallel_pdbs_spin.setToolTip("Number of PDB files analyzed in parallel across CPU workers.")
        form.addRow(QLabel("Parallel PDBs:"), self.parallel_pdbs_spin)

        self.gpu_batch_spin = QSpinBox()
        self.gpu_batch_spin.setRange(1, 32)
        self.gpu_batch_spin.setValue(6)
        self.gpu_batch_spin.setToolTip("Number of PDB files grouped per CUDA GPU contact batch.")
        form.addRow(QLabel("GPU Batch Size:"), self.gpu_batch_spin)

        self.resume_cb = QCheckBox("Resume (Skip already completed PDBs)")
        self.resume_cb.setChecked(False)
        self.resume_cb.setToolTip("Skip PDBs whose outputs already exist in the output folder.")
        form.addRow(self.resume_cb)

        self.continue_on_error_cb = QCheckBox("Skip failed/disconnected PDBs & continue")
        self.continue_on_error_cb.setChecked(True)
        self.continue_on_error_cb.setToolTip(
            "Isolate problematic PDBs (e.g., detached residues > cutoff), save failed_pdbs_report.csv, "
            "and continue processing remaining structures."
        )
        form.addRow(self.continue_on_error_cb)

        splitter.addWidget(config_group)

        # Hetatm selection group
        het_group = QGroupBox("HETATM / Ligand Selection (Optional)")
        het_layout = QHBoxLayout(het_group)

        self.pdb_list_widget = QListWidget()
        self.pdb_list_widget.currentItemChanged.connect(self._on_pdb_item_selected)
        het_layout.addWidget(self.pdb_list_widget, stretch=1)

        het_right = QVBoxLayout()
        self.het_check_all_cb = QCheckBox("Check All for Selected PDB")
        self.het_check_all_cb.stateChanged.connect(self._on_het_check_all)
        het_right.addWidget(self.het_check_all_cb)

        self.het_list_widget = QListWidget()
        self.het_list_widget.itemChanged.connect(self._on_het_item_changed)
        het_right.addWidget(self.het_list_widget, stretch=1)
        het_layout.addLayout(het_right, stretch=2)

        splitter.addWidget(het_group)
        splitter.setSizes([380, 620])
        layout.addWidget(splitter, stretch=1)

        return tab

    def _build_comparator_tab(self) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        form.setSpacing(10)

        self.cmp_source_edit = QLineEdit()
        self.cmp_source_edit.setPlaceholderText("RINProcess output folder for source state (e.g., apo)...")
        form.addRow("Source Network Dir:", self._with_browse(self.cmp_source_edit))

        self.cmp_target_edit = QLineEdit()
        self.cmp_target_edit.setPlaceholderText("RINProcess output folder for target state (e.g., holo)...")
        form.addRow("Target Network Dir:", self._with_browse(self.cmp_target_edit))

        self.cmp_output_edit = QLineEdit()
        self.cmp_output_edit.setPlaceholderText("Directory where comparison results will be saved...")
        form.addRow("Comparison Output Dir:", self._with_browse(self.cmp_output_edit))

        self.cmp_pairs_edit = QLineEdit()
        self.cmp_pairs_edit.setPlaceholderText('Optional, space-separated: A:10;A:144 A:12;A:56')
        form.addRow("Residue Pairs:", self.cmp_pairs_edit)

        self.cmp_modes_spin = QSpinBox()
        self.cmp_modes_spin.setRange(1, 200)
        self.cmp_modes_spin.setValue(20)
        form.addRow("Laplacian Modes (num_modes):", self.cmp_modes_spin)

        note = QLabel(
            "Note: RINProcess must be executed first with Betweenness, Closeness, and Degree "
            "enabled for both source and target structures."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #4b5563; font-style: italic;")
        form.addRow(note)

        return tab

    def _with_browse(self, line_edit: QLineEdit) -> QWidget:
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line_edit, stretch=1)
        btn = QPushButton("Browse")
        btn.clicked.connect(lambda: self._browse_dir(line_edit))
        row.addWidget(btn)
        return container

    def _attach_log_handler(self) -> None:
        self._log_signaler = _QtLogSignaler()
        self._log_signaler.log_message.connect(self.log_view.appendPlainText)
        self._qt_log_handler = QtLogHandler(self._log_signaler)
        self._qt_log_handler.setLevel(logging.INFO)
        logging.getLogger().addHandler(self._qt_log_handler)

    def _refresh_device_status(self) -> None:
        info = get_device_info()
        if info.cuda_available:
            self.hw_badge_label.setText(f"Detected: {info.label}")
            self.hw_badge_label.setStyleSheet(
                "padding: 6px 10px; border-radius: 4px; background-color: #dcfce7; "
                "color: #166534; font-weight: bold;"
            )
        else:
            self.hw_badge_label.setText(f"Detected: {info.label}")
            self.hw_badge_label.setStyleSheet(
                "padding: 6px 10px; border-radius: 4px; background-color: #fef3c7; "
                "color: #92400e; font-weight: bold;"
            )

    def _browse_dir(self, target_edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Directory")
        if path:
            target_edit.setText(path)

    def _browse_traj_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select MD Trajectory PDB", "", "PDB Files (*.pdb);;All Files (*)"
        )
        if path:
            self.traj_file_edit.setText(path)

    def _browse_input_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Folder Containing PDB Files")
        if not path:
            return
        self.input_folder_edit.setText(path)
        self._populate_pdb_list(Path(path))

    def _populate_pdb_list(self, folder: Path) -> None:
        self.pdb_list_widget.clear()
        self.het_list_widget.clear()
        self._hetatm_cache.clear()
        self._selected_hetatms.clear()
        self._current_pdb_stem = None

        pdb_files = sorted(folder.glob("*.pdb"))
        for pdb_file in pdb_files:
            item = QListWidgetItem(pdb_file.stem)
            item.setData(Qt.UserRole, str(pdb_file))
            self.pdb_list_widget.addItem(item)

        self.progress_pdb_label.setText(f"Loaded {len(pdb_files)} PDB file(s) from {folder.name}.")

    def _on_pdb_item_selected(self, current: Optional[QListWidgetItem], _prev) -> None:
        self.het_list_widget.blockSignals(True)
        self.het_check_all_cb.blockSignals(True)
        self.het_list_widget.clear()
        self.het_check_all_cb.setChecked(False)

        if current is None:
            self._current_pdb_stem = None
            self.het_list_widget.blockSignals(False)
            self.het_check_all_cb.blockSignals(False)
            return

        stem = current.text()
        pdb_path = Path(current.data(Qt.UserRole))
        self._current_pdb_stem = stem

        if stem not in self._hetatm_cache:
            self._hetatm_cache[stem] = parse_hetatms_from_pdb(pdb_path)

        selected = self._selected_hetatms.setdefault(stem, set())
        hetatms = self._hetatm_cache[stem]
        for tup in hetatms:
            item = QListWidgetItem(str(tup))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setData(Qt.UserRole, tup)
            item.setCheckState(Qt.Checked if tup in selected else Qt.Unchecked)
            self.het_list_widget.addItem(item)

        if hetatms and len(selected) == len(hetatms):
            self.het_check_all_cb.setChecked(True)

        self.het_list_widget.blockSignals(False)
        self.het_check_all_cb.blockSignals(False)

    def _on_het_check_all(self, state: int) -> None:
        if self._current_pdb_stem is None:
            return
        checked = state == Qt.Checked.value or state == Qt.Checked
        selected = self._selected_hetatms.setdefault(self._current_pdb_stem, set())
        self.het_list_widget.blockSignals(True)
        for idx in range(self.het_list_widget.count()):
            item = self.het_list_widget.item(idx)
            tup = item.data(Qt.UserRole)
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            if checked:
                selected.add(tup)
            else:
                selected.discard(tup)
        self.het_list_widget.blockSignals(False)

    def _on_het_item_changed(self, item: QListWidgetItem) -> None:
        if self._current_pdb_stem is None:
            return
        tup = item.data(Qt.UserRole)
        selected = self._selected_hetatms.setdefault(self._current_pdb_stem, set())
        if item.checkState() == Qt.Checked:
            selected.add(tup)
        else:
            selected.discard(tup)

    def _build_calculation_options(self) -> dict:
        return {
            "remove_hydrogen": {"is_checked": self.remove_h_cb.isChecked(), "value": 0},
            "cutoff": {"is_checked": self.cutoff_cb.isChecked(), "value": float(self.cutoff_spin.value())},
            "betweenness": {"is_checked": self.bet_cb.isChecked(), "value": int(self.bet_spin.value())},
            "closeness": {"is_checked": self.clos_cb.isChecked(), "value": int(self.clos_spin.value())},
            "degree": {"is_checked": self.deg_cb.isChecked(), "value": int(self.deg_spin.value())},
            "cluster_number": {"is_checked": self.cluster_cb.isChecked(), "value": int(self.cluster_spin.value())},
        }

    def _build_ligand_dict(self) -> Optional[dict]:
        cleaned = {k: sorted(list(v)) for k, v in self._selected_hetatms.items() if v}
        return cleaned if cleaned else None

    def _on_start_clicked(self) -> None:
        selected_device = self.device_combo.currentData()

        if self.mode_tabs.currentIndex() == 0:
            # RIN Process
            output_path = self.output_folder_edit.text().strip()
            if not output_path:
                QMessageBox.warning(self, "Missing Output Folder", "Please select an output folder.")
                return

            input_tab_idx = self.input_tabs.currentIndex()
            input_path = None
            pdb_ids = None
            trajectory_file = None

            if input_tab_idx == 0:
                input_path = self.input_folder_edit.text().strip()
                if not input_path or not os.path.isdir(input_path):
                    QMessageBox.warning(self, "Missing Input Folder", "Please select a valid PDB input folder.")
                    return
            elif input_tab_idx == 1:
                pdb_ids = self.pdb_ids_edit.text().strip()
                if not pdb_ids:
                    QMessageBox.warning(self, "Missing PDB IDs", "Please enter one or more 4-letter PDB IDs.")
                    return
            else:
                trajectory_file = self.traj_file_edit.text().strip()
                if not trajectory_file or not os.path.isfile(trajectory_file):
                    QMessageBox.warning(self, "Missing Snapshot File", "Please select a valid MD trajectory PDB file.")
                    return

            kwargs = dict(
                output_path=output_path,
                input_path=input_path,
                pdb_ids=pdb_ids,
                trajectory_file=trajectory_file,
                stride=int(self.stride_spin.value()),
                calculation_options=self._build_calculation_options(),
                ligand_dict=self._build_ligand_dict(),
                device=selected_device,
                parallel_pdbs=int(self.parallel_pdbs_spin.value()),
                gpu_batch_size=int(self.gpu_batch_spin.value()),
                resume=self.resume_cb.isChecked(),
                continue_on_error=self.continue_on_error_cb.isChecked(),
            )
            self._last_output_path = output_path
            self._launch_worker("rin", kwargs)
        else:
            # Network Comparator
            src = self.cmp_source_edit.text().strip()
            tgt = self.cmp_target_edit.text().strip()
            out = self.cmp_output_edit.text().strip()
            if not src or not tgt or not out:
                QMessageBox.warning(
                    self, "Missing Directories", "Please select Source, Target, and Output directories."
                )
                return

            pairs_raw = self.cmp_pairs_edit.text().strip()
            residue_pairs = None
            if pairs_raw:
                try:
                    residue_pairs = parse_residue_pairs(pairs_raw.split())
                except Exception as exc:
                    QMessageBox.warning(self, "Invalid Residue Pairs", f"Could not parse residue pairs:\n{exc}")
                    return

            cmp_device = "cpu" if selected_device == "legacy" else selected_device
            kwargs = dict(
                source_input_path=src,
                target_input_path=tgt,
                output_path=out,
                residue_pairs=residue_pairs,
                num_modes=int(self.cmp_modes_spin.value()),
                device=cmp_device,
            )
            self._last_output_path = out
            self._launch_worker("compare", kwargs)

    def _launch_worker(self, mode: str, kwargs: dict) -> None:
        self._cancel_event = threading.Event()
        self.progress_bar.setValue(0)
        self.progress_pdb_label.setText("Starting...")
        self.progress_time_label.setText("Elapsed: 00:00  |  ETA: --:--")
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.mode_tabs.setEnabled(False)
        self.device_combo.setEnabled(False)

        self._worker = RINWorker(mode=mode, kwargs=kwargs, cancel_event=self._cancel_event)
        self._worker.progress_updated.connect(self._on_progress_updated)
        self._worker.finished_ok.connect(self._on_worker_finished)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_progress_updated(self, event: ProgressEvent) -> None:
        self.progress_bar.setValue(int(round(event.overall_fraction * 1000)))
        if event.total_items > 0:
            item_part = f"PDB {event.current_item} / {event.total_items}"
            if event.item_name:
                item_part += f" ({event.item_name})"
            stage_part = f"{event.stage} [{event.stage_index}/{event.total_stages}]"
            self.progress_pdb_label.setText(f"{item_part}  —  {stage_part}")
        else:
            self.progress_pdb_label.setText(event.stage)

        self.progress_time_label.setText(
            f"Elapsed: {_format_duration(event.elapsed_seconds)}  |  ETA: {_format_duration(event.eta_seconds)}"
        )

    def _reset_controls(self) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.mode_tabs.setEnabled(True)
        self.device_combo.setEnabled(True)

    def _on_worker_finished(self, message: str, has_failed: bool) -> None:
        self.progress_bar.setValue(1000)
        first_line = message.splitlines()[0] if message else "Completed"
        self.progress_pdb_label.setText(first_line)
        self._reset_controls()
        if has_failed:
            QMessageBox.warning(self, "Completed with Skipped/Failed PDBs", message)
        else:
            QMessageBox.information(self, "Completed", message)

    def _on_worker_cancelled(self, message: str) -> None:
        self.progress_pdb_label.setText(f"Cancelled: {message}")
        self._reset_controls()
        QMessageBox.information(self, "Cancelled", message)

    def _on_worker_failed(self, error_msg: str) -> None:
        self.progress_pdb_label.setText("Error occurred — see log for details.")
        self._reset_controls()
        QMessageBox.critical(self, "Execution Error", error_msg)

    def _on_cancel_clicked(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.cancel_btn.setEnabled(False)
            self.progress_pdb_label.setText("Cancellation requested — stopping after current step...")

    def _on_open_output_folder(self) -> None:
        target = self._last_output_path
        if not target:
            target = (
                self.output_folder_edit.text().strip()
                if self.mode_tabs.currentIndex() == 0
                else self.cmp_output_edit.text().strip()
            )
        if target and os.path.isdir(target):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(target)))
        else:
            QMessageBox.information(
                self,
                "Output Folder Not Found",
                "Please select or generate an existing output folder first.",
            )

    def _on_save_log(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Execution Log", "rinpy_log.txt", "Text Files (*.txt)")
        if path:
            Path(path).write_text(self.log_view.toPlainText(), encoding="utf-8")
            QMessageBox.information(self, "Saved", f"Log saved to:\n{path}")

    def _open_user_manual(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        pdf_path = repo_root / "assets" / "RinPy_GUI_User_Manual.pdf"
        if pdf_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf_path)))
        else:
            QMessageBox.information(self, "User Manual", "User manual PDF not found in assets/.")

    def _show_about(self) -> None:
        info = get_device_info()
        QMessageBox.about(
            self,
            "About RinPy GUI",
            f"<b>RinPy v{__version__}</b><br>"
            "Residue Interaction Network for Protein Structures<br><br>"
            "Open-source PySide6 GUI with real-time progress bar and CUDA GPU acceleration.<br><br>"
            f"<b>Detected Hardware:</b> {info.label}",
        )

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Process Running",
                "An analysis is still running. Cancel and exit?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            if self._cancel_event is not None:
                self._cancel_event.set()
            self._worker.wait(5000)

        logging.getLogger().removeHandler(self._qt_log_handler)
        super().closeEvent(event)


def launch_gui() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = RinPyMainWindow()
    window.show()
    return app.exec()


def main() -> None:
    sys.exit(launch_gui())


if __name__ == "__main__":
    main()
