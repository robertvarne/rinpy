# -*- coding: utf-8 -*-
"""Headless Qt smoke test for the open-source RinPy PySide6 GUI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from rinpy.gui.app import RinPyMainWindow, parse_hetatms_from_pdb
from rinpy.progress import ProgressEvent

TESTS_DIR = Path(__file__).resolve().parent
KRAS_SOS1_DIR = TESTS_DIR / "kras_sos1_input"


def test_parse_hetatms_from_case_study():
    pdb_file = KRAS_SOS1_DIR / "6epl.pdb"
    assert pdb_file.exists()
    hetatms = parse_hetatms_from_pdb(pdb_file)
    assert isinstance(hetatms, list)


def test_gui_window_instantiates_and_updates_progress():
    app = QApplication.instance() or QApplication([])
    win = RinPyMainWindow()
    try:
        win._populate_pdb_list(KRAS_SOS1_DIR)
        assert win.pdb_list_widget.count() == 5
        assert win.device_combo.count() == 4
        assert "Detected:" in win.hw_badge_label.text()
        assert win.resume_cb.isChecked() is False
        assert win.continue_on_error_cb.isChecked() is True
        assert win.open_output_btn.text() == "Open Output Folder"

        evt = ProgressEvent(
            module="RINProcess",
            current_item=2,
            total_items=5,
            item_name="6EPM",
            stage="Centrality Analyzer",
            stage_index=2,
            total_stages=5,
            overall_fraction=0.35,
            elapsed_seconds=12.4,
            eta_seconds=23.0,
        )
        win._on_progress_updated(evt)
        assert win.progress_bar.value() == 350
        assert "PDB 2 / 5" in win.progress_pdb_label.text()
        assert "6EPM" in win.progress_pdb_label.text()
        assert "ETA: 00:23" in win.progress_time_label.text()
    finally:
        win.close()
        app.processEvents()
