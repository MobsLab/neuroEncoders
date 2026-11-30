#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 27 21:28:52 2020

@author: quarantine-charenton
"""

import os

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import copy
import json
import os
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
from warnings import warn

import dill as pickle
import h5py
import hdf5plugin  # noqa: F401
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
from joblib import Parallel, delayed
from matplotlib.cbook import boxplot_stats
from matplotlib.patches import Patch, Rectangle
from pynapple import (
    IntervalSet,
    Ts,
    TsGroup,
    Tsd,
    TsdFrame,
    TsdTensor,
    compute_perievent,
    compute_tuning_curves,
)
from scipy.io import loadmat
from scipy.linalg import orth
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.special import softmax
from scipy.stats import pearsonr, spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import FastICA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from statannotations.Annotator import Annotator
from tqdm.auto import tqdm

from neuroencoders.importData.epochs_management import get_epochs_mask, inEpochsMask
from neuroencoders.importData.gui_elements import connect_points
from neuroencoders.importData.rawdata_parser import get_behavior
from neuroencoders.resultAnalysis import print_results
from neuroencoders.resultAnalysis.paper_figures import PaperFigures
from neuroencoders.resultAnalysis.print_results import EC
from neuroencoders.transformData.linearizer import UMazeLinearizer
from neuroencoders.utils.PathForExperiments import path_for_experiments
from neuroencoders.utils.func_wrappers import timing
from neuroencoders.utils.global_classes import (
    PHASE_MAPPING,
    ZONEDEF,
    ZONELABELS,
    ZONE_COLORS,
    Params,
    Project,
    SpatialConstraintsMixin,
    TuningCurvesPlotter,
    _compute_tuning_curves_for_result,
    gaussian_filter_nan,
    get_max_nb_spikes,
    topological_smooth,
)
from neuroencoders.utils.global_classes import (
    DataHelper as DataHelperClass,
)
from neuroencoders.utils.viz_params import (
    ALL_STIMS_COLOR,
    GROUPS_PALETTE,
    RIPPLES_COLOR,
)
from neuroencoders.utils.wrappers import LazyBreathing, LazySleepScoring

EXPORT_COLS = [
    "mouse",
    "manipe",
    "mouse_name",
    "phase",
    "winMS",
    "time",
    "x",
    "y",
    "head_dir",
    "thigmo",
    "head_dir_hat",
    "thigmo_hat",
    "x_hat",
    "y_hat",
    "linear",
    "linear_hat",
    "speed",
    "is_ripples",
    "is_freezing",
    "is_slow_freezing",
    "is_fast_freezing",
    "is_stim",
    "is_fast",
    "maxp",
    "entropy",
    "breathing_rate",
    "is_sws",
    "is_rem",
    "is_microwake",
    "is_wake_in_sleep",
    "bayes_x",
    "bayes_y",
    "bayes_linear",
]
[EXPORT_COLS.append(f"{zone}_epoch") for zone in ZONELABELS]

SLEEP_STAGE_MAPPING = {
    "is_sws": "SWS",
    "is_rem": "REM",
    "is_microwake": "MicroWake",
    "is_wake_in_sleep": "Wake",
}
EPOCH_MAPPING = {f"{k}_epoch": i for i, k in enumerate(ZONELABELS)}

DEFAULT_THRESHOLD_SD = 4


plt.style.use("neuroencoders.mobs")


class LazyMouseResult:
    """Lightweight proxy that instantiates and loads a Mouse_Results object ON DEMAND.

    Stores only string paths and configuration scalar parameters until an attribute or method
    is accessed, keeping startup RAM near zero and initialization instantaneous.
    """

    __slots__ = ("_kwargs", "_resolved")

    def __init__(self, **kwargs):
        object.__setattr__(self, "_kwargs", kwargs)
        object.__setattr__(self, "_resolved", None)

    def _resolve(self):
        """Instantiates Mouse_Results and loads data on first access."""
        if self._resolved is None:
            kwargs = self._kwargs.copy()
            suffix = kwargs.pop("suffix", f"_{kwargs.get('phase', '')}")
            add_training = kwargs.pop("add_training", False)
            add_full_pre = kwargs.pop("add_full_pre", False)
            load_pickle = kwargs.pop("load_pickle", False)
            load_bayes = kwargs.pop("load_bayes", False)
            which = kwargs.get("which", "ann")

            # 1. Instantiate heavy Mouse_Results object
            obj = Mouse_Results(**kwargs)

            # 2. Perform deferred data loading
            try:
                obj.load_data(
                    suffixes=[suffix],
                    add_training=add_training,
                    add_full_pre=add_full_pre,
                    load_pickle=load_pickle,
                )
                if load_bayes or which in ["both", "bayes"]:
                    try:
                        obj.load_bayes(
                            suffixes=[suffix],
                            add_training=add_training,
                            add_full_pre=add_full_pre,
                            **kwargs,
                        )
                    except Exception as e:
                        warn(
                            f"Warning: Failed to load Bayes data for {kwargs.get('mouse_name', 'unknown')} with suffix '{suffix}': {e}"
                        )
            except FileNotFoundError:
                obj.load_data(
                    suffixes=[suffix],
                    add_training=False,
                    add_full_pre=False,
                    load_pickle=load_pickle,
                )
                if load_bayes or which in ["both", "bayes"]:
                    try:
                        obj.load_bayes(
                            suffixes=[suffix],
                            add_training=False,
                            add_full_pre=False,
                            **kwargs,
                        )
                    except Exception as e:
                        warn(
                            f"Warning: Failed to load Bayes data for {kwargs.get('mouse_name', 'unknown')} with suffix '{suffix}': {e}"
                        )

            object.__setattr__(self, "_resolved", obj)
        return self._resolved

    def unload(self):
        """Explicitly release heavy Mouse_Results from memory when finished."""
        object.__setattr__(self, "_resolved", None)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._resolve(), name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        setattr(self._resolve(), name, value)

    def __call__(self, *args, **kwargs):
        return self._resolve()(*args, **kwargs)

    def __getitem__(self, key):
        return self._resolve()[key]

    def __repr__(self):
        if self._resolved is None:
            m = self._kwargs.get("mouse_name", "unknown")
            p = self._kwargs.get("phase", "unknown")
            return f"<LazyMouseResult [Unloaded] mouse={m} phase={p}>"
        return repr(self._resolved)

    def __str__(self):
        if self._resolved is None:
            return repr(self)
        return str(self._resolved)

    # --- Pickling & Serialization Support ---

    def __getstate__(self):
        """Strips resolved heavy instance when pickling to keep IPC transfers < 1KB."""
        return {"_kwargs": self._kwargs}

    def __setstate__(self, state):
        object.__setattr__(self, "_kwargs", state["_kwargs"])
        object.__setattr__(self, "_resolved", None)

    def __reduce__(self):
        return (LazyMouseResult, (), self.__getstate__())


class AssemblyReactivationPipeline:
    """Unified pipeline for computing neural assembly reactivation and spatial mapping."""

    # =========================================================================
    # MAIN PIPELINE ENTRY POINT
    # =========================================================================

    def compute_assembly_reactivation(
        self,
        results_df: pd.DataFrame,
        winMS: int = 100,
        match_winMS: Optional[int] = None,
        template_period: str = "cond",
        subtask: Optional[str] = None,
        num_templates: int = 3,
        method: str = "pca_ica",
        interval_minutes: Optional[float] = None,
        y_target: str = "breathing",
        keep_place_cells_only: bool = False,
        keep_mua: bool = True,
        keep_interneurons: bool = True,
        force: bool = False,
        random_state: int = 42,
        max_templates: int = 5,
        fig: bool = False,
        save_fig_path: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Compute population reactivation strength across behavioral blocks.

        Parameters
        ----------
        winMS : int
            Bin width in milliseconds.
        match_winMS : Optional[int]
            If provided, reactivation strength will be computed using the specified bin width for the full session, while the assembly templates will be extracted using `winMS`.
        subtask : Optional[str]
            Sub-intervals to intersect with the template period (e.g., 'cond+mov' for movement periods during conditioning).
        template_period : str
            Epoch to build assembly templates from ('cond', 'wake', 'condMov', 'condFree', 'postRip', 'condRip').
        num_templates : int
            Maximum number of assembly templates to extract.
        method : str
            Extraction paradigm:
            - 'pca'     : Classical PCA (Peyrache et al. 2010)
            - 'pca_ica' : Whitened FastICA bounded by Marchenko-Pastur limit (Lopes-dos-Santos et al. 2013)
            - 'ica'     : Direct FastICA extraction
        keep_mua : bool
            Whether to include Multi-Unit Activity (MUA) channels.
        keep_interneurons : bool
            Whether to include inhibitory interneurons.
        force : bool
            Force re-computation of unit classifications.
        random_state : int
            Seed for FastICA reproducibility.
        max_templates : int
            Upper cap on generated plots per session.
        fig : bool
            If True, generates assembly weight stem plots, epoch bars, and spatial maps.
        save_fig_path : str, optional
            Output folder path for saving figures.
        """
        bin_size_sec = winMS / 1000.0
        match_bin_size_sec = (
            match_winMS / 1000.0 if match_winMS is not None else bin_size_sec
        )
        use_pc_only = kwargs.get("use_pc_only", False)
        keep_place_cells_only = keep_place_cells_only or use_pc_only

        if keep_place_cells_only:
            print("Note: Only place cells will be retained for assembly extraction.")

        all_session_data: Dict[str, Any] = {}
        if "mouse_name" not in results_df.index.names:
            if "mouse_name" in results_df.columns:
                results_df = results_df.set_index(["mouse_name"], append=True)
            elif (
                "manipe" in results_df.index.names and "mouse" in results_df.index.names
            ):
                mouse_name = (
                    "M"
                    + results_df.index.get_level_values("mouse").astype(str)
                    + results_df.index.get_level_values("manipe").astype(str)
                )
                results_df["mouse_name"] = mouse_name
                results_df = results_df.set_index(["mouse_name"], append=True)

        for (mouse_name, manipe), df in results_df.groupby(by=["mouse_name", "manipe"]):
            results = df.iloc[0].results
            session_id = f"{mouse_name}_{manipe}"

            components = (
                [comp.strip() for comp in subtask.split("+")] if subtask else ""
            )
            print_sub = (" during " + " & ".join(components)) if components else ""
            print(
                f"Processing {session_id} using '{method}' ({template_period}{print_sub})..."
            )

            def get_sub_intervals(sub_name):
                """Helper to retrieve sub-intervals cleanly with '+' intersection support."""
                sub_name = sub_name.lower()
                components = [comp.strip() for comp in sub_name.split("+")]
                combined_intervals = None

                for comp in components:
                    if "ripple" in comp:
                        current_intervals = results.DataHelper.get_ripples_epochs(
                            0.07, 0.07
                        )
                    elif "freeze" in comp:
                        current_intervals = results.DataHelper.get_freeze_epochs()
                    elif "mov" in comp:
                        current_intervals = results.DataHelper.get_mov_epochs()
                    elif "sws" in comp or "nrem" in comp:
                        current_intervals = results.DataHelper.get_sws_epochs(
                            network_path=results.network_path
                        )
                    elif "rem" in comp:
                        current_intervals = results.DataHelper.get_rem_epochs(
                            network_path=results.network_path
                        )
                    else:
                        raise ValueError(f"Unknown subtask component: {comp}")

                    if combined_intervals is None:
                        combined_intervals = current_intervals
                    else:
                        combined_intervals = combined_intervals.intersect(
                            current_intervals
                        )

                return combined_intervals

            # ------------------------------------------------------------------
            # 1. Spike Parsing & Cell-Type Sub-Filtering
            # ------------------------------------------------------------------
            spike_group = results.DataHelper.get_spike_data()
            if len(spike_group) < 5:
                continue

            neuron_types = self._get_neuron_classifications_safe(
                results, force=force, n_cells=len(spike_group)
            )
            original_keys = list(spike_group.keys())

            valid_indices = []
            valid_keys = []
            for idx, n_type in enumerate(neuron_types):
                n_str = str(n_type).lower()
                if keep_place_cells_only and "pc" not in n_str:
                    continue
                if "mua" in n_str and not keep_mua:
                    continue
                if "interneuron" in n_str and not keep_interneurons:
                    continue
                valid_indices.append(idx)
                valid_keys.append(original_keys[idx])

            if len(valid_indices) < 4:
                warn(
                    f"Session {session_id} has too few valid neurons ({len(valid_indices)}). Skipping."
                )
                continue

            valid_indices = np.array(valid_indices)
            filtered_spikes = TsGroup({i: spike_group[i] for i in valid_keys})
            filtered_types = np.array(neuron_types)[valid_indices]
            cell_labels = [f"Cell_{i}" for i in valid_keys]

            # ------------------------------------------------------------------
            # 2. Extract Macro Phase Epochs
            # ------------------------------------------------------------------
            epochs = self._extract_session_epochs(results)

            # ------------------------------------------------------------------
            # 3. Bin Full Session Spike Activity (Q-Matrix)
            # ------------------------------------------------------------------
            q_tsd_template = filtered_spikes.count(bin_size_sec)

            # Map requested template interval configuration
            template_interval = self._resolve_template_interval(template_period, epochs)

            if interval_minutes is not None:
                print(
                    f"Will restrict template interval of {template_period} to the first {interval_minutes} minutes."
                )
                t_start = template_interval.start[0]
                end_time = t_start + (interval_minutes * 60)
                template_interval = template_interval.intersect(
                    IntervalSet([t_start, end_time])
                )

            if subtask is not None:
                try:
                    template_interval = template_interval.intersect(
                        get_sub_intervals(subtask)
                    )
                except Exception as e:
                    print(
                        f"Warning: Could not intersect {template_period} with {subtask}: {e}"
                    )

            # Restrict and Standardize Template
            q_template_raw_tsgroup = q_tsd_template.restrict(template_interval)
            q_template_raw = q_template_raw_tsgroup.values
            time_template_raw = q_template_raw_tsgroup.index
            if time_template_raw.size < 30:
                warn(
                    f"Template interval for {session_id} is too short ({time_template_raw.size} bins). Skipping this session."
                )
                continue

            num_bins, num_neurons = q_template_raw.shape
            if num_bins < 10 or num_neurons < 2:
                continue

            mean_t = np.mean(q_template_raw, axis=0)
            std_t = np.std(q_template_raw, axis=0) + 1e-12
            q_template = np.nan_to_num((q_template_raw - mean_t) / std_t)

            # ------------------------------------------------------------------
            # 4. Assembly Extraction (PCA vs PCA+ICA vs ICA)
            # ------------------------------------------------------------------
            method_clean = str(method).lower()
            from sklearn.exceptions import ConvergenceWarning

            try:
                if method_clean == "pca":
                    assemblies, eigenvalues, lambda_max, percentile_shuff = (
                        self._extract_pca(
                            q_template, num_bins, num_neurons, num_templates
                        )
                    )
                elif method_clean == "pca_ica":
                    try:
                        assemblies, eigenvalues, lambda_max, percentile_shuff = (
                            self._extract_pca_ica(
                                q_template,
                                num_bins,
                                num_neurons,
                                num_templates,
                                random_state,
                            )
                        )
                    except ConvergenceWarning as e:
                        warn(
                            f"Warning: Assembly extraction did not converge for {session_id}. You probably don't have enough data points (found {num_bins=}): {e}"
                        )
                elif method_clean == "ica":
                    assemblies, eigenvalues, lambda_max, percentile_shuff = (
                        self._extract_ica(
                            q_template, num_neurons, num_templates, random_state
                        )
                    )
                elif method_clean == "pls":
                    if y_target == "latency":
                        latency_shock_zone_post = (
                            results.DataHelper.get_first_entry_latency(
                                session_type="TestPost", zone="Shock"
                            )
                        )
                        latency_shock_zone_pre = (
                            results.DataHelper.get_first_entry_latency(
                                session_type="TestPre", zone="Shock"
                            )
                        )
                        delta = latency_shock_zone_post - latency_shock_zone_pre
                    elif y_target == "occupancy":
                        occup_shock_zone_post = results.DataHelper.get_zone_occupancy(
                            session_type="TestPost", zone="Shock"
                        )
                        occup_shock_zone_pre = results.DataHelper.get_zone_occupancy(
                            session_type="TestPre", zone="Shock"
                        )
                        delta = occup_shock_zone_post - occup_shock_zone_pre
                    elif y_target == "breathing":
                        respi_spectro = results.DataHelper.get_respi_data(
                            network_path=results.network_path
                        )
                        breathing_rate, power = (
                            results.DataHelper.compute_breathing_rate(
                                spectro_tsd=respi_spectro
                            )
                        )
                        delta = np.nan_to_num(
                            breathing_rate.interpolate(Ts(time_template_raw)).values
                        )
                    else:
                        raise ValueError(
                            f"Unknown y_target '{y_target}'. Supported: 'latency', 'occupancy', 'breathing'"
                        )
                    assemblies, eigenvalues, lambda_max, percentile_shuff = (
                        self._extract_pls_assembly(q_template, delta)
                    )

                else:
                    raise ValueError(
                        f"Unknown method '{method}'. Supported: 'pca', 'pca_ica', 'ica'"
                    )
            except Exception as e:
                warn(
                    f"Warning: Assembly extraction failed for {session_id}, mouse {mouse_name} and manipe {manipe} using method '{method_clean}': {e}"
                )
                continue

            # ------------------------------------------------------------------
            # 5. Full Session Projection & Reactivation Strength
            # ------------------------------------------------------------------
            match_q_tsd = filtered_spikes.count(match_bin_size_sec)
            q_full_norm = (match_q_tsd.values - np.mean(match_q_tsd.values, axis=0)) / (
                np.std(match_q_tsd.values, axis=0) + 1e-12
            )
            q_full_norm = np.nan_to_num(q_full_norm)

            pc_scores: Dict[int, Tsd] = {}
            rs_templates: Dict[int, Tsd] = {}
            actual_templates = min(num_templates, assemblies.shape[1])

            for idx_t in range(actual_templates):
                v_i = assemblies[:, idx_t]

                # Linear score projection
                score_t = np.dot(q_full_norm, v_i)
                pc_scores[idx_t] = Tsd(t=match_q_tsd.index, d=score_t)

                # Projector Matrix with diagonal set to 0 (remove single-neuron bias)
                single_neuron_contrib = np.dot(q_full_norm**2, v_i**2)
                rs_vector = (score_t**2) - single_neuron_contrib
                rs_tsd = Tsd(t=match_q_tsd.index, d=rs_vector)

                # Automatic Sign Polarity Correction for PCA
                if method_clean == "pca" or method_clean == "pca_ica":
                    rs_tsd = self._correct_pca_polarity(
                        rs_tsd, epochs["pre_test"], epochs["post_test"]
                    )

                rs_templates[idx_t] = rs_tsd

            # ------------------------------------------------------------------
            # 6. Spatial Positions & Summaries
            # ------------------------------------------------------------------
            pos_dict = self._extract_position_data(results)

            event_intervals = {
                "cond_ripples": epochs["cond"].intersect(epochs["ripples"]),
                "cond_no_ripples": epochs["cond"].set_diff(epochs["ripples"]),
                "cond_freeze": epochs["cond"].intersect(epochs["freeze"]),
                "cond_move": epochs["cond"].intersect(epochs["mov"]),
                "cond_stim": epochs["cond"].intersect(epochs["stim"]),
                "pre_sleep_sws": epochs["pre_sleep"].intersect(epochs["sws"]),
                "post_sleep_sws": epochs["post_sleep"].intersect(epochs["sws"]),
                "pre_sleep_rem": epochs["pre_sleep"].intersect(epochs["rem"]),
                "post_sleep_rem": epochs["post_sleep"].intersect(epochs["rem"]),
            }

            template_summaries = {
                idx_t: self._summarize_reactivation_strengths(
                    rs_tsd, epochs, event_intervals
                )
                for idx_t, rs_tsd in rs_templates.items()
            }

            # ------------------------------------------------------------------
            # 7. Visualization Sub-Module Calls
            # ------------------------------------------------------------------
            if fig:
                self._plot_assembly_weights(
                    session_id,
                    assemblies,
                    filtered_types,
                    cell_labels,
                    eigenvalues,
                    lambda_max,
                    max_templates,
                    template_period,
                    method_clean,
                    save_fig_path,
                )
                self._plot_epoch_comparison(
                    session_id, rs_templates, eigenvalues, epochs, save_fig_path
                )

                if len(pos_dict["x"]) > 0 and 0 in rs_templates:
                    self._plot_spatial_maps(
                        session_id,
                        rs_templates[0],
                        pos_dict,
                        epochs["hab"].union(epochs["pre_test"]),
                        epochs["cond"],
                        save_fig_path,
                    )

            # ------------------------------------------------------------------
            # 8. Output Dictionary Construction
            # ------------------------------------------------------------------
            all_session_data[session_id] = {
                "rs": rs_templates,
                "pc_scores": pc_scores,
                "weights": assemblies[:, :actual_templates],
                "eigenvectors": assemblies[:, :actual_templates],
                "neuron_labels": cell_labels,
                "neuron_types": filtered_types,
                "cell_ids": list(filtered_spikes.keys()),
                "spikes": filtered_spikes,
                "summaries": template_summaries,
                "method": method_clean,
                "stats": {
                    "eigenvalues": eigenvalues[:actual_templates],
                    "marcenko_pastur": lambda_max,
                    "shuffle_max": percentile_shuff,
                },
                "epochs": epochs,
                "positions": pos_dict,
                "lfp": results.DataHelper.get_lfp_data(
                    channel_type="ripple", network_path=results.network_path
                ),
                "session_id": session_id,
                "winMS": winMS,
                "match_winMS": match_winMS,
            }

        all_session_data["winMS"] = winMS
        all_session_data["match_winMS"] = match_winMS
        all_session_data["template"] = template_period
        all_session_data["method"] = method

        return all_session_data

    def compute_latent_assembly_reactivation(
        self,
        results_df: pd.DataFrame,
        winMS: int = 100,
        match_winMS: Optional[int] = None,
        template_period: str = "cond",
        subtask: Optional[str] = None,
        num_templates: int = 15,
        interval_minutes: Optional[float] = None,
        method: str = "pca_ica",
        y_target: str = "latency",
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Computes continuous latent manifold reactivation strength across behavioral blocks.

        Supports PCA, PCA+ICA (Lopes-dos-Santos et al. 2013), and direct FastICA extraction
        on Transformer hidden layer activations (e.g., 128D).
        """
        match_winMS_val = match_winMS if match_winMS is not None else winMS
        all_session_data = {}

        for (mouse_name, manipe), df in results_df.groupby(by=["mouse_name", "manipe"]):
            results = df.iloc[0].results
            session_id = f"{mouse_name}_{manipe}"

            print_sub = f" + {subtask}" if subtask else ""
            print(
                f"Processing Latents {session_id} using '{method}' ({template_period}{print_sub})..."
            )

            def get_sub_intervals(sub_name):
                """Helper to retrieve sub-intervals cleanly with '+' intersection support."""
                sub_name = sub_name.lower()
                components = [comp.strip() for comp in sub_name.split("+")]
                combined_intervals = None

                for comp in components:
                    if "ripple" in comp:
                        current_intervals = results.DataHelper.get_ripples_epochs(
                            before=0.07, after=0.07
                        )
                    elif "freeze" in comp:
                        current_intervals = results.DataHelper.get_freeze_epochs()
                    elif "mov" in comp:
                        current_intervals = results.DataHelper.get_mov_epochs()
                    elif "sws" in comp or "nrem" in comp:
                        current_intervals = results.DataHelper.get_sws_epochs(
                            network_path=results.network_path
                        )
                    elif "rem" in comp:
                        current_intervals = results.DataHelper.get_rem_epochs(
                            network_path=results.network_path
                        )
                    else:
                        raise ValueError(f"Unknown subtask component: {comp}")

                    if combined_intervals is None:
                        combined_intervals = current_intervals
                    else:
                        combined_intervals = combined_intervals.intersect(
                            current_intervals
                        )

                return combined_intervals

            base_results_path = os.path.join(
                results.projectPath.experimentPath, "results"
            )
            base_results_path_sleep = os.path.join(
                results.projectPath.experimentPath, "results_Sleep"
            )

            # ------------------------------------------------------------------
            # 1. HELPER: Load and combine latents dynamically for a specific winMS
            # ------------------------------------------------------------------
            def load_stitched_latents(target_winMS: int):
                try:
                    idWin = results.timeWindows.index(target_winMS)
                except ValueError:
                    raise ValueError(
                        f"Window {target_winMS}ms not found in results.timeWindows"
                    )

                phases_to_load = ["_pre", "_cond", "_post", "_training"]
                stitched_t = []
                stitched_l = []

                # A. Awake Phases
                for p_suffix in phases_to_load:
                    if (
                        hasattr(results, "resultsNN_phase_pkl")
                        and p_suffix in results.resultsNN_phase_pkl
                    ):
                        pkl_data = results.resultsNN_phase_pkl[p_suffix]
                        # Check pooled first, then standard
                        target_key = (
                            "latent_output_pooled"
                            if "latent_output_pooled" in pkl_data
                            else "latent_output"
                        )

                        if (
                            target_key in pkl_data
                            and len(pkl_data[target_key]) >= idWin + 1
                            and pkl_data[target_key][idWin] is not None
                            and "times" in results.resultsNN_phase[p_suffix]
                        ):
                            data_mat = pkl_data[target_key][idWin]
                            if data_mat.ndim == 3:
                                warn(
                                    f"Latent output for {p_suffix} at window {target_winMS}ms is 3D. Ensure flattening."
                                )

                            stitched_t.append(
                                results.resultsNN_phase[p_suffix]["times"][
                                    idWin
                                ].flatten()
                            )
                            stitched_l.append(data_mat)
                            continue

                    # Fallback to loading from disk
                    h5_path = os.path.join(
                        base_results_path,
                        str(target_winMS),
                        f"decoding_results{p_suffix}.h5",
                    )
                    npz_path = os.path.join(
                        base_results_path,
                        str(target_winMS),
                        f"decoding_results{p_suffix}.npz",
                    )
                    pkl_path = os.path.join(
                        base_results_path,
                        str(target_winMS),
                        f"decoding_results{p_suffix}.pkl",
                    )

                    if os.path.exists(h5_path):
                        with h5py.File(h5_path, "r") as loaded_h5:
                            if "latent_output_pooled" in loaded_h5:
                                l_data = np.array(loaded_h5["latent_output_pooled"])
                            elif "latent_output" in loaded_h5:
                                l_data = np.array(loaded_h5["latent_output"])
                            else:
                                raise ValueError(f"Missing latents in {h5_path}")

                            stitched_t.append(
                                results.resultsNN_phase[p_suffix]["times"][
                                    idWin
                                ].flatten()
                            )  # for now we force using the times from resultsNN because they are float32 (and pkl is float16)
                            stitched_l.append(l_data)
                    elif os.path.exists(npz_path):
                        with np.load(npz_path, allow_pickle=True) as loaded_npz:
                            if "latent_output_pooled" in loaded_npz:
                                l_data = np.array(loaded_npz["latent_output_pooled"])
                            elif "latent_output" in loaded_npz:
                                l_data = np.array(loaded_npz["latent_output"])
                            else:
                                raise ValueError(f"Missing latents in {npz_path}")

                            stitched_t.append(
                                results.resultsNN_phase[p_suffix]["times"][
                                    idWin
                                ].flatten()
                            )  # for now we force using the times from resultsNN because they are float32 (and pkl is float16)
                            stitched_l.append(l_data)
                    elif os.path.exists(pkl_path):
                        with open(pkl_path, "rb") as f:
                            temp_pkl = pickle.load(f)
                            l_data = np.array(
                                temp_pkl.get(
                                    "latent_output_pooled",
                                    temp_pkl.get("latent_output"),
                                )
                            )
                            stitched_t.append(
                                results.resultsNN_phase[p_suffix]["times"][
                                    idWin
                                ].flatten()
                            )  # for now we force using the times from resultsNN because they are float32 (and pkl is float16)
                            stitched_l.append(l_data)

                # B. Sleep Phases
                for sleep_name in results.DataHelper.fullBehavior["Times"].get(
                    "sleepNames", []
                ):
                    h5_path = os.path.join(
                        base_results_path_sleep,
                        str(target_winMS),
                        sleep_name,
                        "decoding_results.h5",
                    )
                    npz_path = os.path.join(
                        base_results_path_sleep,
                        str(target_winMS),
                        sleep_name,
                        "decoding_results.npz",
                    )
                    pkl_path = os.path.join(
                        base_results_path_sleep,
                        str(target_winMS),
                        sleep_name,
                        "decoding_results.pkl",
                    )

                    if os.path.exists(h5_path):
                        with h5py.File(h5_path, "r") as loaded_h5:
                            l_data = np.array(
                                loaded_h5.get(
                                    "latent_output_pooled",
                                    loaded_h5.get("latent_output"),
                                )
                            )
                            stitched_t.append(
                                results.resultsNN_phase[p_suffix]["times"][
                                    idWin
                                ].flatten()
                            )  # for now we force using the times from resultsNN because they are float32 (and pkl is float16)
                            stitched_l.append(l_data)
                    elif os.path.exists(npz_path):
                        with np.load(npz_path, allow_pickle=True) as loaded_npz:
                            stitched_t.append(
                                results.resultsNN_phase[p_suffix]["times"][
                                    idWin
                                ].flatten()
                            )  # for now we force using the times from resultsNN because they are float32 (and pkl is float16)
                            l_data = np.array(
                                loaded_npz.get(
                                    "latent_output_pooled",
                                    loaded_npz.get("latent_output"),
                                )
                            )
                            stitched_l.append(l_data)
                    elif os.path.exists(pkl_path):
                        with open(pkl_path, "rb") as f:
                            temp_pkl = pickle.load(f)
                            l_data = np.array(
                                temp_pkl.get(
                                    "latent_output_pooled",
                                    temp_pkl.get("latent_output"),
                                )
                            )
                            stitched_t.append(
                                results.resultsNN_phase[p_suffix]["times"][
                                    idWin
                                ].flatten()
                            )  # for now we force using the times from resultsNN because they are float32 (and pkl is float16)
                            stitched_l.append(l_data)

                if not stitched_l:
                    return None

                flat_t = np.concatenate(stitched_t, dtype=np.float32)
                flat_l = np.concatenate(stitched_l, axis=0, dtype=np.float32)
                return TsdFrame(t=flat_t, d=flat_l)

            # ------------------------------------------------------------------
            # 2. Extract Template Latents & Match Latents
            # ------------------------------------------------------------------
            try:
                template_latent_tsd = load_stitched_latents(winMS)
                match_latent_tsd = load_stitched_latents(match_winMS_val)
            except Exception as e:
                print(f"Skipping {mouse_name}: Failed to load latents - {e}")
                continue

            if template_latent_tsd is None or match_latent_tsd is None:
                print(f"Skipping {mouse_name}: No latent data could be collected.")
                continue

            # ------------------------------------------------------------------
            # 3. Define template interval mapping windows
            # ------------------------------------------------------------------
            epochs = self._extract_session_epochs(results)
            template_interval = self._resolve_template_interval(template_period, epochs)

            if interval_minutes is not None:
                print(
                    f"Will restrict template interval of {template_period} to the first {interval_minutes} minutes."
                )
                t_start = template_interval.start[0]
                end_time = t_start + (interval_minutes * 60)
                template_interval = template_interval.intersect(
                    IntervalSet([t_start, end_time])
                )

            if subtask is not None:
                try:
                    template_interval = template_interval.intersect(
                        get_sub_intervals(subtask)
                    )
                except Exception as e:
                    print(
                        f"Warning: Could not intersect {template_period} with {subtask}: {e}"
                    )

            # Extract Target Latent Template Matrix
            lat_template = template_latent_tsd.restrict(template_interval)
            lat_template_values = lat_template.values

            n_bins, n_dim = lat_template_values.shape
            if n_bins < 10 or n_dim < 2:
                warn(
                    f"Skipping {mouse_name}: Template window has insufficient data frames."
                )
                continue

            # Standardize latent dimensions for extraction
            l_temp_mean = np.mean(lat_template_values, axis=0)
            l_temp_std = np.std(lat_template_values, axis=0) + 1e-12
            lat_template_std = np.nan_to_num(
                (lat_template_values - l_temp_mean) / l_temp_std
            )

            # ----------------------------------------------------------------------
            # 4. MANIFOLD TEMPLATE EXTRACTION (PCA vs PCA+ICA vs ICA vs PLS)
            # ----------------------------------------------------------------------
            clean_method = str(method).lower()

            # Note: We pass lat_template_std as the q_template, and n_dim as num_neurons
            if clean_method == "pca":
                assembly_weights, eigenvalues, lambda_max, percentile_shuff = (
                    self._extract_pca(lat_template_std, n_bins, n_dim, num_templates)
                )
            elif clean_method == "pca_ica":
                assembly_weights, eigenvalues, lambda_max, percentile_shuff = (
                    self._extract_pca_ica(
                        lat_template_std, n_bins, n_dim, num_templates, random_state
                    )
                )
            elif clean_method == "ica":
                assembly_weights, eigenvalues, lambda_max, percentile_shuff = (
                    self._extract_ica(
                        lat_template_std, n_dim, num_templates, random_state
                    )
                )
            elif clean_method == "pls":
                if y_target == "latency":
                    latency_shock_zone_post = results.DatHelper.get_first_entry_latency(
                        session_type="TestPost", zone="Shock"
                    )
                    latency_shock_zone_pre = results.DatHelper.get_first_entry_latency(
                        session_type="TestPre", zone="Shock"
                    )
                    delta = latency_shock_zone_post - latency_shock_zone_pre
                elif y_target == "occupancy":
                    occup_shock_zone_post = results.DatHelper.get_zone_occupancy(
                        session_type="TestPost", zone="Shock"
                    )
                    occup_shock_zone_pre = results.DatHelper.get_zone_occupancy(
                        session_type="TestPre", zone="Shock"
                    )
                    delta = occup_shock_zone_post - occup_shock_zone_pre
                else:
                    raise ValueError(
                        f"Unknown y_target '{y_target}'. Supported: 'latency', 'occupancy'"
                    )

                assembly_weights, eigenvalues, lambda_max, percentile_shuff = (
                    self._extract_pls_assembly(lat_template_std, delta)
                )
            else:
                raise ValueError(
                    f"Unknown extraction method '{clean_method}'. Choose 'pca', 'pca_ica', 'ica', or 'pls'."
                )

            n_comp = assembly_weights.shape[1]
            # ----------------------------------------------------------------------
            # 5. PROJECT CONTINUOUS MATCH TIMELINE & COMPUTE REACTIVATION
            # ----------------------------------------------------------------------
            lat_full_norm = (
                match_latent_tsd.values - np.mean(match_latent_tsd.values, axis=0)
            ) / (np.std(match_latent_tsd.values, axis=0) + 1e-12)
            lat_full_norm = np.nan_to_num(lat_full_norm)

            pc_scores = {}
            rs_templates = {}

            for idx_t in range(n_comp):
                v_i = assembly_weights[:, idx_t].copy()

                # --- FIX 1: Sign Ambiguity ---
                if np.abs(np.min(v_i)) > np.max(v_i):
                    v_i = -v_i
                    assembly_weights[:, idx_t] = v_i

                # Linear score projection
                score_t = np.dot(lat_full_norm, v_i)
                pc_scores[idx_t] = Tsd(t=match_latent_tsd.index, d=score_t)

                # --- FIX 2: Strict Co-Fluctuation (Remove single-dimension bias) ---
                single_dim_contrib = np.dot(lat_full_norm**2, v_i**2)
                rs_vector = (score_t**2) - single_dim_contrib
                rs_tsd = Tsd(t=match_latent_tsd.index, d=rs_vector)

                # Automatic Sign Polarity Correction for PCA
                if clean_method == "pca" or clean_method == "pca_ica":
                    rs_tsd = self._correct_pca_polarity(
                        rs_tsd, epochs["pre_test"], epochs["post_test"]
                    )

                rs_templates[idx_t] = rs_tsd

            # ----------------------------------------------------------------------
            # 6. Collect Summaries & Metadata
            # ----------------------------------------------------------------------
            event_intervals = {
                "cond_ripples": epochs["cond"].intersect(epochs["ripples"]),
                "cond_no_ripples": epochs["cond"].set_diff(epochs["ripples"]),
                "cond_freeze": epochs["cond"].intersect(epochs["freeze"]),
                "cond_move": epochs["cond"].intersect(epochs["mov"]),
                "cond_stim": epochs["cond"].intersect(epochs["stim"]),
                "pre_sleep_sws": epochs["pre_sleep"].intersect(epochs["sws"]),
                "post_sleep_sws": epochs["post_sleep"].intersect(epochs["sws"]),
                "pre_sleep_rem": epochs["pre_sleep"].intersect(epochs["rem"]),
                "post_sleep_rem": epochs["post_sleep"].intersect(epochs["rem"]),
            }

            template_summaries = {}
            for idx_t, rs_tsd in rs_templates.items():
                template_summaries[idx_t] = self._summarize_reactivation_strengths(
                    rs_tsd, epochs, event_intervals
                )

            # Unified dictionary mapping exactly to spike format for downstream compatibility
            all_session_data[f"{mouse_name}_{manipe}"] = {
                "rs": rs_templates,
                "pc_scores": pc_scores,
                "weights": assembly_weights,
                "eigenvectors": assembly_weights,
                "summaries": template_summaries,
                "method": clean_method,
                "stats": {
                    "eigenvalues": eigenvalues[:n_comp]
                    if "eigenvalues" in locals()
                    else None,
                    "marcenko_pastur": lambda_max,
                },
                "epochs": epochs,
                "positions": {
                    "x": results.DataHelper.fullBehavior["Positions"][:, 0],
                    "y": results.DataHelper.fullBehavior["Positions"][:, 1],
                    "time": results.DataHelper.fullBehavior["positionTime"].flatten(),
                    "linear": results.l_function(
                        results.DataHelper.fullBehavior["Positions"][:, :2],
                    )[1].flatten(),
                },
                "session_id": f"{mouse_name}_{manipe}",
                "winMS": winMS,
                "match_winMS": match_winMS_val,
            }

        all_session_data["winMS"] = winMS
        all_session_data["match_winMS"] = match_winMS_val
        all_session_data["template"] = template_period
        all_session_data["method"] = method

        return all_session_data

    # =========================================================================
    # HELPER COMPUTATIONS & SUB-METHODS
    # =========================================================================

    @staticmethod
    def _get_neuron_classifications_safe(
        results: Any, force: bool, n_cells: int
    ) -> np.ndarray:
        try:
            try:
                return results.DataHelper.get_neuron_classifications(force=force)
            except FileNotFoundError:
                return results.DataHelper.get_neuron_classifications(
                    folder=results.network_path, force=force
                )
        except AttributeError:
            warn(
                "Neuron classification data missing. Defaulting all units to 'SUA_pyramidal'."
            )
            return np.array(["SUA_pyramidal"] * n_cells)

    @staticmethod
    def _extract_session_epochs(results: Any) -> Dict[str, IntervalSet]:
        pre_epoch, _ = results.get_epoch_interval("pre_test")
        pre_sleep, _ = results.get_epoch_interval("pre_sleep")
        cond_epoch, _ = results.get_epoch_interval("cond")
        post_epoch, _ = results.get_epoch_interval("post_test")
        post_sleep, _ = results.get_epoch_interval("post_sleep")
        hab_epoch, _ = results.get_epoch_interval("hab")

        sws_epochs = results.DataHelper.get_sws_epochs(
            network_path=results.network_path
        )
        rem_epochs = results.DataHelper.get_rem_epochs(
            network_path=results.network_path
        )
        ripples_epochs = results.DataHelper.get_ripples_epochs(before=0.07, after=0.07)
        mov_epochs = results.DataHelper.get_mov_epochs()

        try:
            freeze_epochs = results.DataHelper.get_freeze_epochs()
        except AttributeError:
            freeze_epochs = IntervalSet(start=[], end=[])

        try:
            stim_epochs = results.DataHelper.get_stim_epochs(before=0.05, after=0.05)
        except AttributeError:
            stim_epochs = IntervalSet(start=[], end=[])

        return {
            "pre_test": pre_epoch,
            "pre": pre_epoch,
            "pre_sleep": pre_sleep,
            "pre_sleep_sws": pre_sleep.intersect(sws_epochs),
            "pre_sleep_rem": pre_sleep.intersect(rem_epochs),
            "hab": hab_epoch,
            "cond": cond_epoch,
            "cond_freeze": cond_epoch.intersect(freeze_epochs),
            "cond_ripples": cond_epoch.intersect(ripples_epochs),
            "cond_no_ripples": cond_epoch.set_diff(ripples_epochs),
            "cond_move": cond_epoch.intersect(mov_epochs),
            "cond_stim": cond_epoch.intersect(stim_epochs),
            "post_test": post_epoch,
            "post": post_epoch,
            "post_sleep": post_sleep,
            "post_sleep_sws": post_sleep.intersect(sws_epochs),
            "post_sleep_rem": post_sleep.intersect(rem_epochs),
            "sws": sws_epochs,
            "rem": rem_epochs,
            "ripples": ripples_epochs,
            "mov": mov_epochs,
            "freeze": freeze_epochs,
            "stim": stim_epochs,
        }

    @staticmethod
    def _resolve_template_interval(
        template_period: str, epochs: Dict[str, IntervalSet]
    ) -> IntervalSet:
        if template_period == "wake":
            return (
                epochs["pre_test"]
                .union(epochs["hab"])
                .union(epochs["cond"])
                .union(epochs["post_test"])
            )
        elif template_period == "cond":
            return epochs["cond"]
        elif template_period == "condMov":
            return epochs["cond"].intersect(epochs["mov"])
        elif template_period == "condFree":
            return epochs["cond"].intersect(epochs["freeze"])
        elif template_period == "postRip":
            return epochs["post_test"].intersect(epochs["ripples"])
        elif template_period == "condRip":
            return epochs["cond"].intersect(epochs["ripples"])
        elif template_period == "pre_sleep":
            return epochs["pre_sleep"]
        elif template_period == "post_sleep":
            return epochs["post_sleep"]
        else:
            if epochs.get(template_period) is not None:
                return epochs[template_period]
            raise ValueError(
                f"Unknown template window specification: {template_period}"
            )

    @staticmethod
    def _extract_pca(
        q_template: np.ndarray, num_bins: int, num_neurons: int, num_templates: int
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        corr_matrix = np.corrcoef(q_template, rowvar=False)
        corr_matrix = np.nan_to_num(corr_matrix)
        np.fill_diagonal(corr_matrix, 0)

        eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
        sort_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sort_idx]
        assemblies = eigenvectors[:, sort_idx]

        lambda_max = float((1.0 + np.sqrt(num_neurons / float(num_bins))) ** 2)

        # Surrogate Shuffling Benchmark
        shuffled_q = q_template.copy()
        for col in range(num_neurons):
            shuffled_q[:, col] = np.random.permutation(shuffled_q[:, col])
        shuff_corr = np.corrcoef(shuffled_q, rowvar=False)
        np.fill_diagonal(shuff_corr, 0)
        shuff_values, _ = np.linalg.eigh(np.nan_to_num(shuff_corr))
        percentile_shuff = float(np.percentile(shuff_values, 100))

        return assemblies[:, :num_templates], eigenvalues, lambda_max, percentile_shuff

    @staticmethod
    def _extract_pca_ica(
        q_template: np.ndarray,
        num_bins: int,
        num_neurons: int,
        num_templates: int,
        random_state: int,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        q_template = np.nan_to_num(q_template)
        corr_matrix = np.dot(q_template.T, q_template) / float(num_bins)
        corr_matrix = np.nan_to_num(corr_matrix)

        eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
        idx_sorted = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx_sorted]
        eigenvalues = eigenvalues[idx_sorted]

        lambda_max = float((1.0 + np.sqrt(num_neurons / float(num_bins))) ** 2)
        sig_mask = eigenvalues > lambda_max
        if not np.any(sig_mask):
            sig_mask[: min(num_templates, num_neurons)] = True

        n_sig = min(int(np.sum(sig_mask)), num_templates)
        v_sig = eigenvectors[:, :n_sig]
        l_sig = eigenvalues[:n_sig]
        l_sig_safe = np.clip(l_sig, a_min=1e-12, a_max=None)  # Avoid division by zero

        # Project onto whitened subspace
        whitened_template = np.dot(
            q_template, np.dot(v_sig, np.diag(1.0 / np.sqrt(l_sig_safe)))
        )
        import warnings

        from sklearn.exceptions import ConvergenceWarning

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)

            try:
                ica = FastICA(
                    n_components=n_sig,
                    whiten=False,
                    random_state=random_state,
                    max_iter=1000,
                    tol=1e-4,
                )
                ica.fit(whitened_template)
            except ConvergenceWarning:
                print(
                    f"Warning: FastICA did not converge with {num_neurons=}. Consider increasing max_iter or adjusting tol."
                )
                ica = FastICA(
                    n_components=n_sig,
                    whiten=False,
                    random_state=random_state,
                    max_iter=5000,
                    tol=1e-2,
                )
                ica.fit(whitened_template)

        unmixing = ica.components_
        mix_weights = np.dot(v_sig, np.dot(np.diag(np.sqrt(l_sig)), unmixing.T))
        norms = np.linalg.norm(mix_weights, axis=0, keepdims=True) + 1e-12
        assembly_weights = mix_weights / norms

        for i in range(assembly_weights.shape[1]):
            if np.abs(np.min(assembly_weights[:, i])) > np.max(assembly_weights[:, i]):
                assembly_weights[:, i] = -assembly_weights[:, i]

        return assembly_weights, eigenvalues, lambda_max, lambda_max

    @staticmethod
    def _extract_ica(
        q_template: np.ndarray, num_neurons: int, num_templates: int, random_state: int
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        n_comp = min(num_templates, num_neurons)
        ica = FastICA(n_components=n_comp, random_state=random_state, max_iter=1000)
        ica.fit(q_template)

        comp_weights = ica.components_.T
        norms = np.linalg.norm(comp_weights, axis=0, keepdims=True) + 1e-12
        assembly_weights = comp_weights / norms
        eigenvalues = np.ones(n_comp)

        return assembly_weights, eigenvalues, np.nan, np.nan

    @staticmethod
    def _extract_pls_assembly(
        q_template: np.ndarray,  # Neural spiking (Time x Neurons)
        y_target: np.ndarray,  # Behavioral target (Time x 1)
        num_components: int = 1,
    ):
        """
        Extracts an assembly mathematically constrained to covary with a behavioral target.
        Returns the standard 4-tuple to match PCA/ICA pipelines.
        """

        # Initialize PLS
        pls = PLSRegression(n_components=num_components)

        # Fit the model: Find neural weights that best predict Y over time
        pls.fit(q_template, y_target)

        # The 'x_weights_' matrix contains the assembly weights for each neuron!
        assembly_weights = pls.x_weights_

        # Normalize weights to unit vector (standard practice for projection)
        norms = np.linalg.norm(assembly_weights, axis=0, keepdims=True) + 1e-12
        assembly_weights = assembly_weights / norms

        # Pseudo-eigenvalues: the variance captured by the PLS projection scores
        eigenvalues = np.var(pls.x_scores_, axis=0)

        # PLS doesn't use the Marchenko-Pastur bound or shuffles, so return defaults
        lambda_max = 0.0
        percentile_shuff = 0.0

        return assembly_weights, eigenvalues, lambda_max, percentile_shuff

    @staticmethod
    def _correct_pca_polarity(
        rs_tsd: Tsd, pre_epoch: IntervalSet, post_epoch: IntervalSet
    ) -> Tsd:
        try:
            mean_pre = np.mean(rs_tsd.restrict(pre_epoch).values)
            mean_post = np.mean(rs_tsd.restrict(post_epoch).values)
            if max(abs(mean_pre), abs(mean_post)) != max(mean_pre, mean_post):
                return rs_tsd * -1.0
        except Exception:
            pass
        return rs_tsd

    @staticmethod
    def _extract_position_data(results: Any) -> Dict[str, np.ndarray]:
        try:
            pos_x = results.DataHelper.fullBehavior["Positions"][:, 0]
            pos_y = results.DataHelper.fullBehavior["Positions"][:, 1]
            pos_t = results.DataHelper.fullBehavior["positionTime"].flatten()
            linear_pos = results.l_function(
                results.DataHelper.fullBehavior["Positions"][:, :2]
            )[1].flatten()
        except Exception:
            pos_x, pos_y, pos_t, linear_pos = (
                np.array([]),
                np.array([]),
                np.array([]),
                np.array([]),
            )

        return {"x": pos_x, "y": pos_y, "time": pos_t, "linear": linear_pos}

    @staticmethod
    def _summarize_reactivation_strengths(
        rs_tsd: Tsd,
        macro_epochs: Dict[str, IntervalSet],
        event_epochs: Dict[str, IntervalSet],
    ) -> Dict[str, float]:
        out = {}
        all_epochs = {**macro_epochs, **event_epochs}
        for name, ep in all_epochs.items():
            if ep is None or len(ep) == 0:
                out[name] = np.nan
                continue
            try:
                vals = rs_tsd.restrict(ep).values
                out[name] = float(np.nanmean(vals)) if vals.size > 0 else np.nan
            except Exception:
                out[name] = np.nan
        return out

    # =========================================================================
    # SUB-FUNCTIONS FOR PLOTTING
    # =========================================================================

    @staticmethod
    def _plot_assembly_weights(
        session_id: str,
        assemblies: np.ndarray,
        filtered_types: np.ndarray,
        cell_labels: List[str],
        eigenvalues: np.ndarray,
        lambda_max: float,
        max_templates: int,
        template_period: str,
        method: str,
        save_fig_path: Optional[str],
    ):
        color_map = {
            "SUA_pyramidal": "#77AC30",
            "SUA_interneuron": "#0072BD",
            "SUA_unclassified": "#7F7F7F",
            "MUA": "#D95319",
            "unclassified": "#7F7F7F",
        }

        num_templates = min(assemblies.shape[1], max_templates)
        for idx_t in range(num_templates):
            if np.isfinite(lambda_max) and eigenvalues[idx_t] < 0.9 * lambda_max:
                warn(
                    f"Skipping plot for template {idx_t + 1}: Eigenvalue below MP threshold."
                )
                break

            fig, ax = plt.subplots(figsize=(10, 4))
            w = assemblies[:, idx_t]
            mu_w, std_w = np.mean(w), np.std(w)

            for n_type in np.unique(filtered_types):
                m_idx = np.where(filtered_types == n_type)[0]
                c = color_map.get(n_type, "#7F7F7F")

                marker, stem, _ = ax.stem(
                    m_idx, w[m_idx], linefmt=c, markerfmt="o", label=n_type
                )
                plt.setp(marker, markerfacecolor=c, markeredgecolor=c, markersize=5)
                plt.setp(stem, color=c)

            ax.axhline(mu_w + 2 * std_w, color="r", linestyle="--", label="±2 SD")
            ax.axhline(mu_w - 2 * std_w, color="r", linestyle="--")
            ax.set_xticks(np.arange(len(w)))
            ax.set_xticklabels(cell_labels, rotation=90, fontsize=6)
            ax.set_ylabel("Weight")
            ax.set_title(
                f"{session_id} | {method.upper()} Pattern #{idx_t + 1} ({template_period})"
            )
            ax.set_ylim([-0.55, 0.55])
            ax.legend(loc="upper right", frameon=False)
            plt.tight_layout()

            if save_fig_path:
                os.makedirs(save_fig_path, exist_ok=True)
                fig.savefig(
                    f"{save_fig_path}/{session_id}_weight_pattern_{idx_t + 1}.png",
                    dpi=200,
                )
            plt.close(fig)

    @staticmethod
    def _plot_epoch_comparison(
        session_id: str,
        rs_templates: Dict[int, Tsd],
        eigenvalues: np.ndarray,
        epochs: Dict[str, IntervalSet],
        save_fig_path: Optional[str],
    ):
        pre_sws_rs = [
            np.nanmean(rs.restrict(epochs["pre_sleep_sws"]).values)
            for rs in rs_templates.values()
        ]
        hab_rs = [
            np.nanmean(rs.restrict(epochs["hab"]).values)
            for rs in rs_templates.values()
        ]
        cond_rs = [
            np.nanmean(rs.restrict(epochs["cond"]).values)
            for rs in rs_templates.values()
        ]
        post_sws_rs = [
            np.nanmean(rs.restrict(epochs["post_sleep_sws"]).values)
            for rs in rs_templates.values()
        ]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        # Pre vs Post Scatter
        norm_evals = (
            eigenvalues / np.max(eigenvalues)
            if np.max(eigenvalues) > 0
            else eigenvalues
        )
        scatter = axes[0].scatter(
            pre_sws_rs,
            post_sws_rs,
            c=norm_evals[: len(pre_sws_rs)],
            cmap="viridis",
            alpha=0.8,
        )

        if (
            len(pre_sws_rs) > 1
            and np.all(np.isfinite(pre_sws_rs))
            and np.all(np.isfinite(post_sws_rs))
        ):
            r_val, p_val = stats.pearsonr(pre_sws_rs, post_sws_rs)
            axes[0].set_title(f"Pre vs Post SWS (r={r_val:.2f}, p={p_val:.3f})")

        min_v = min(pre_sws_rs + post_sws_rs)
        max_v = max(pre_sws_rs + post_sws_rs)
        axes[0].plot([min_v, max_v], [min_v, max_v], "k:")
        axes[0].set_xlabel("Reactivation (Pre-Sleep SWS)")
        axes[0].set_ylabel("Reactivation (Post-Sleep SWS)")
        fig.colorbar(scatter, ax=axes[0], label="Normalized Eigenvalue")

        # Epoch Bar Chart
        epoch_names = ["PreSleep", "Hab", "Cond", "PostSleep"]
        means = [
            np.nanmean(pre_sws_rs),
            np.nanmean(hab_rs),
            np.nanmean(cond_rs),
            np.nanmean(post_sws_rs),
        ]
        sems = [
            stats.sem(pre_sws_rs, nan_policy="omit"),
            stats.sem(hab_rs, nan_policy="omit"),
            stats.sem(cond_rs, nan_policy="omit"),
            stats.sem(post_sws_rs, nan_policy="omit"),
        ]

        axes[1].bar(
            epoch_names,
            means,
            yerr=sems,
            color=["#CCCCCC", "#CAE62F", "#E60000", "#333333"],
            edgecolor="k",
            capsize=4,
        )
        axes[1].set_ylabel("Reactivation Score")
        axes[1].set_title("Mean Reactivation Across Epochs")
        plt.tight_layout()

        if save_fig_path:
            os.makedirs(save_fig_path, exist_ok=True)
            fig.savefig(f"{save_fig_path}/{session_id}_epoch_comparison.png", dpi=200)
        plt.close(fig)

    @staticmethod
    def _plot_spatial_maps(
        session_id: str,
        rs_tsd: Tsd,
        pos_dict: Dict[str, np.ndarray],
        hab_ep: IntervalSet,
        cond_ep: IntervalSet,
        save_fig_path: Optional[str],
    ):
        px = pos_dict.get("x", np.array([]))
        py = pos_dict.get("y", np.array([]))
        pt = pos_dict.get("time", np.array([]))

        # Filter out non-finite baseline tracking coordinates
        valid_pos = np.isfinite(px) & np.isfinite(py) & np.isfinite(pt)
        if np.sum(valid_pos) < 10:
            warn(
                f"Skipping spatial map for {session_id}: insufficient valid position tracking data."
            )
            return

        px_clean, py_clean, pt_clean = px[valid_pos], py[valid_pos], pt[valid_pos]

        def _grid_bin(ep: IntervalSet) -> np.ndarray:
            rs_sub = rs_tsd.restrict(ep)
            if len(rs_sub) == 0:
                return np.zeros((10, 10))
            t_sub = rs_sub.index
            v_sub = rs_sub.values

            x_interp = np.interp(t_sub, pt_clean, px_clean, left=np.nan, right=np.nan)
            y_interp = np.interp(t_sub, pt_clean, py_clean, left=np.nan, right=np.nan)

            valid_mask = (
                np.isfinite(x_interp) & np.isfinite(y_interp) & np.isfinite(v_sub)
            )
            if np.sum(valid_mask) < 10:
                return np.zeros((10, 10))

            x_valid = x_interp[valid_mask]
            y_valid = y_interp[valid_mask]
            v_valid = v_sub[valid_mask]
            stat, _, _, _ = stats.binned_statistic_2d(
                x_valid, y_valid, v_valid, statistic="mean", bins=10
            )
            return np.nan_to_num(stat)

        grid_hab = _grid_bin(hab_ep)
        grid_cond = _grid_bin(cond_ep)

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        vmax = max(np.max(grid_hab), np.max(grid_cond))
        vmin = min(np.min(grid_hab), np.min(grid_cond))

        im0 = axes[0].imshow(
            grid_hab.T, origin="lower", cmap="hot", vmin=vmin, vmax=vmax
        )
        axes[0].set_title("Habituation Map")
        fig.colorbar(im0, ax=axes[0])

        im1 = axes[1].imshow(
            grid_cond.T, origin="lower", cmap="hot", vmin=vmin, vmax=vmax
        )
        axes[1].set_title("Conditioning Map")
        fig.colorbar(im1, ax=axes[1])

        im2 = axes[2].imshow((grid_cond - grid_hab).T, origin="lower", cmap="bwr")
        axes[2].set_title("Cond - Hab Difference")
        fig.colorbar(im2, ax=axes[2])

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        plt.tight_layout()
        if save_fig_path:
            os.makedirs(save_fig_path, exist_ok=True)
            fig.savefig(
                f"{save_fig_path}/{session_id}_spatial_reactivation.png", dpi=200
            )
        plt.close(fig)


def _normalize_phase_name(phase: Optional[str]) -> str:
    """Normalize phase aliases used across reactivation analyses.

    This disambiguates active pre/post tests from pre/post sleep and keeps the
    original phase names intact when they already match the canonical names.
    """
    if phase is None:
        return ""
    if not isinstance(phase, str):
        return str(phase)

    normalized = re.sub(r"[^a-z0-9]+", "_", phase.strip().lower()).strip("_")
    aliases = {
        "pretest": "pre_test",
        "testpre": "pre_test",
        "test_pre": "pre_test",
        "pre_test": "pre_test",
        "posttest": "post_test",
        "testpost": "post_test",
        "test_post": "post_test",
        "post_test": "post_test",
        "presleep": "pre_sleep",
        "sleeppre": "pre_sleep",
        "pre_sleep": "pre_sleep",
        "postsleep": "post_sleep",
        "sleeppost": "post_sleep",
        "post_sleep": "post_sleep",
        "presleep_sws": "pre_sleep_sws",
        "postsleep_sws": "post_sleep_sws",
        "presleepsw": "pre_sleep_sws",
        "postsleepsw": "post_sleep_sws",
        "pre_sws": "pre_sleep_sws",
        "post_sws": "post_sleep_sws",
        "pre_sleep_sws": "pre_sleep_sws",
        "post_sleep_sws": "post_sleep_sws",
    }
    return aliases.get(normalized, normalized)


def _parse_session_key(session_key: str) -> tuple[str, str]:
    """Split a session key into mouse name and manipulation label."""
    if not isinstance(session_key, str) or "_" not in session_key:
        return session_key, ""
    mouse_name, manipe = session_key.rsplit("_", 1)
    return mouse_name, manipe[:1].upper() + manipe[1:]


def _summarize_reactivation_strengths(
    rs_tsd, epochs: Dict[str, Any], event_intervals=None
):
    """Create a compact summary of reactivation strength across behavioral epochs."""
    summary: Dict[str, float] = {}

    def _safe_mean(interval):
        if interval is None:
            return np.nan
        try:
            values = np.asarray(rs_tsd.restrict(interval).values, dtype=float)
        except Exception:
            return np.nan
        values = values[np.isfinite(values)]
        return float(np.mean(values)) if values.size else np.nan

    for key in (
        "pre_test",
        "pre",
        "pre_sleep",
        "cond",
        "post_test",
        "post",
        "post_sleep",
        "hab",
        "training",
        "testing",
        "sleep",
    ):
        if key in epochs and epochs[key] is not None:
            summary[key] = _safe_mean(epochs[key])

    if "pre_test" in summary and "cond" in summary:
        summary["cond_minus_pre_test"] = summary["cond"] - summary["pre_test"]
    if "post_test" in summary and "cond" in summary:
        summary["cond_minus_post_test"] = summary["cond"] - summary["post_test"]
    if "pre_sleep" in summary and "post_sleep" in summary:
        summary["sleep_delta"] = summary["post_sleep"] - summary["pre_sleep"]
    if "cond" in summary and "pre_sleep" in summary:
        summary["cond_minus_pre_sleep"] = summary["cond"] - summary["pre_sleep"]
    if "cond" in summary and "post_sleep" in summary:
        summary["cond_minus_post_sleep"] = summary["cond"] - summary["post_sleep"]

    if event_intervals:
        for name, interval in event_intervals.items():
            if interval is not None:
                summary[name] = _safe_mean(interval)

    return summary


# %% Info_LFP -> load the InfoLFP.mat file in a DataFrame with the LFPs' path


def Info_LFP(LFP_directory, Info_name="InfoLFP"):
    from os.path import join

    import pandas as pd

    # Loading .mat file

    try:
        Info_path = join(LFP_directory, Info_name + ".mat")
        Info = loadmat(Info_path, squeeze_me=True)
    except FileNotFoundError:
        from os.path import join

        LFP_directory = join(LFP_directory, "LFPData")
        Info_path = join(LFP_directory, Info_name + ".mat")
        Info = loadmat(Info_path, squeeze_me=True)
    Info = Info["InfoLFP"]

    # Getting the features

    Features = list(Info.dtype.names)

    if "channel" in Features:
        channel = Info["channel"].tolist()
        Features.remove("channel")
    else:
        channel = np.arange(0, len(Info[Features[0]].tolist()))

    LFP_Path = []

    for c in channel:
        LFP_Path.append(join(LFP_directory, "LFP" + str(c) + ".mat"))

    LFP_Path = np.transpose(LFP_Path)
    Info_LFP = np.vstack((Info[Features].tolist(), LFP_Path))
    Info_LFP = pd.DataFrame(Info_LFP, index=Features + ["path"], columns=channel)

    return Info_LFP.transpose()


# %% Load_LFP -> load LFP.mat as Tsd or TsdFrame object


def Load_LFP(LFP_path, time_unit="us", frequency=1250.0):
    if isinstance(LFP_path, str):
        try:
            LFP = loadmat(LFP_path, squeeze_me=True)
        except FileNotFoundError:
            from os.path import join

            LFP_path = join(LFP_path, "LFPData", "LFP1.mat")
            LFP = loadmat(LFP_path, squeeze_me=True)
        LFP = LFP["LFP"]
        t = LFP["t"].tolist()
        unit = (t[1] - t[0]) * frequency / 100
        t = unit * t
        data = LFP["data"].tolist()
        return Tsd(t, data, time_units=time_unit)

    else:
        channels = (LFP_path.index).tolist()
        data = []

        for n in channels:
            LFP = loadmat(LFP_path[n], squeeze_me=True)
            LFP = LFP["LFP"]
            dat = LFP["data"].tolist()
            data.append(dat)
        t = LFP["t"].tolist()
        unit = (t[1] - t[0]) * frequency / 100
        t = unit * t
        return TsdFrame(t, np.transpose(data), time_units=time_unit, columns=channels)


# %% Help function for Load_Behav


def Make_Epoch(struc, dic, key, time_unit="us", word="start"):
    try:
        if word in list(struc.dtype.fields.keys()):
            if time_unit == "us":
                struc = struc.tolist()
                # handle tuple to list conversion
                if isinstance(struc, tuple):
                    struc = list(struc)
                struc[1] *= 100  # convert to us
                struc[2] *= 100
            else:
                raise ValueError("Unsupported time unit. Use 'us' for microseconds.")
            dic[key] = IntervalSet(struc[1], struc[2], time_units=time_unit)
        else:
            dic[key] = {}
            for k in list(struc.dtype.fields.keys()):
                Make_Epoch(struc[k], dic[key], k, time_unit=time_unit, word=word)

    except AttributeError:
        Make_Epoch(struc.tolist(), dic, key)


def _parse_tracking_data(Behav_data, keys, time_unit):
    Tracking = {}

    tsd_keys = [key for key in keys if "tsd" in key]
    for key in keys:
        if "LinearDist" in key:
            tsd_keys.append(key)

    for key in tsd_keys:
        tsd_temp = Behav_data[key]

        # Robustly handle MATLAB nested structure
        dat_arr = np.atleast_1d(np.array(tsd_temp["data"]).squeeze())
        t_arr = np.atleast_1d(np.array(tsd_temp["t"]).squeeze())

        if t_arr.dtype == object and t_arr.size > 0:
            t_arr = t_arr.item() if t_arr.ndim == 0 else t_arr[0]
        if dat_arr.dtype == object and dat_arr.size > 0:
            dat_arr = dat_arr.item() if dat_arr.ndim == 0 else dat_arr[0]

        t = np.asarray(t_arr, dtype=np.float64).ravel()
        dat = np.asarray(dat_arr, dtype=np.float64)

        # Correct temporal scaling (seconds to microseconds)
        t = t * 10**6

        new_key = key.replace("tsd", "")
        Tracking[new_key] = Tsd(t, dat.T, time_units=time_unit)

    Pos_keys = [key for key in keys if "Pos" in key]
    for key in Pos_keys:
        if key in keys:
            keys.remove(key)
        Pos_temp = Behav_data[key]

        # Robustly handle matrix array wraps
        pos_arr = np.atleast_1d(np.array(Pos_temp).squeeze())
        if pos_arr.dtype == object and pos_arr.size > 0:
            pos_arr = pos_arr.item() if pos_arr.ndim == 0 else pos_arr[0]
        pos_arr = np.asarray(pos_arr, dtype=np.float64)

        t = pos_arr[:, 0] * 10**6
        d = pos_arr[:, 1:4]

        t = np.asarray(t, dtype=np.float64).ravel()
        Tracking[key] = TsdFrame(t, d, columns=["x", "y", "stim"], time_units=time_unit)

    Im = ["im_diff", "im_diffInit"]
    for key in Im:
        if key in keys:
            keys.remove(key)
            Im_temp = Behav_data[key]

            # Robustly unpack imagery data metrics
            im_arr = np.atleast_1d(np.array(Im_temp).squeeze())
            if im_arr.dtype == object and im_arr.size > 0:
                im_arr = im_arr.item() if im_arr.ndim == 0 else im_arr[0]

            Tracking[key] = pd.DataFrame(
                im_arr, columns=["times", "average change", "pixel range"]
            )

    if "MouseTemp" in keys:
        keys.remove("MouseTemp")
        Temp_temp = Behav_data["MouseTemp"]

        temp_arr = np.atleast_1d(np.array(Temp_temp).squeeze())
        if temp_arr.dtype == object and temp_arr.size > 0:
            temp_arr = temp_arr.item() if temp_arr.ndim == 0 else temp_arr[0]
        temp_arr = np.asarray(temp_arr, dtype=np.float64)

        t = temp_arr[:, 0] * 10**6
        d = temp_arr[:, 1]

        t = np.asarray(t, dtype=np.float64).ravel()
        Tracking["MouseTemp"] = Tsd(t, d, time_units=time_unit)

    return Tracking


def _parse_epoch_data(Behav_data, keys, time_unit):
    Epoch = {}
    Epoch_keys = [key for key in keys if "Epoch" in key]

    for key in Epoch_keys:
        if key in keys:
            keys.remove(key)
        Epoch_temp = Behav_data[key]
        new_key = key.replace("Epoch", "")
        Make_Epoch(struc=Epoch_temp, dic=Epoch, key=new_key, time_unit=time_unit)

    if Epoch:
        epoch_keys = list(Epoch["Session"].keys())
        print(f"Available epochs: {epoch_keys}")

        patterns = {
            "TestPre": r".*[Tt]est[Pp]re\d*.*",
            "TestPost": r".*[Tt]est[Pp]ost\d*.*",
            "Hab": r".*[Hh]ab\d*.*",
            "Cond": r".*[Cc]ond\d*.*",
            "Sleep": r".*[Ss]leep.*",
        }

        for name, pattern in patterns.items():
            matching_keys = [k for k in epoch_keys if re.match(pattern, k)]
            if matching_keys:
                Epoch["Session"][name] = Epoch["Session"][matching_keys[0]]
                for key in matching_keys[1:]:
                    Epoch["Session"][name] = Epoch["Session"][name].union(
                        Epoch["Session"][key]
                    )

        awake_keys = [k for k in epoch_keys if not re.match(r".*[Ss]leep.*", k)]
        if awake_keys:
            Epoch["Session"]["Awake"] = Epoch["Session"][awake_keys[0]]
            for key in awake_keys[1:]:
                Epoch["Session"]["Awake"] = Epoch["Session"]["Awake"].union(
                    Epoch["Session"][key]
                )

    return Epoch


def _parse_other_data(Behav_data, keys, time_unit, Tracking, Epoch):
    Other = {}

    if "tpsCatEvt" in keys and "nameCatEvt" in keys:
        keys.remove("tpsCatEvt")
        keys.remove("nameCatEvt")
        t = Behav_data["tpsCatEvt"]
        name = Behav_data["nameCatEvt"]

        # Robustly handle text / timestamps references from MATLAB
        t_arr = np.atleast_1d(np.array(t).squeeze())
        if t_arr.dtype == object and t_arr.size > 0:
            t_arr = t_arr.item() if t_arr.ndim == 0 else t_arr[0]

        name_arr = np.atleast_1d(np.array(name).squeeze())
        if name_arr.dtype == object and name_arr.size > 0:
            name_arr = name_arr.item() if name_arr.ndim == 0 else name_arr[0]

        t_final = np.atleast_1d(t_arr).ravel()
        name_final = np.atleast_1d(name_arr).ravel()
        Other["CatEvt"] = pd.DataFrame({"t": t_final, "name": name_final})

    if "TTLInfo" in keys:
        keys.remove("TTLInfo")
        TTL = Behav_data["TTLInfo"]

        # Safe extraction for TTL data structs
        start_arr = np.atleast_1d(np.array(TTL["StartSession"]).squeeze())
        stop_arr = np.atleast_1d(np.array(TTL["StopSession"]).squeeze())

        if start_arr.dtype == object and start_arr.size > 0:
            start_arr = start_arr.item() if start_arr.ndim == 0 else start_arr[0]
        if stop_arr.dtype == object and stop_arr.size > 0:
            stop_arr = stop_arr.item() if stop_arr.ndim == 0 else stop_arr[0]

        start = np.asarray(start_arr, dtype=np.float64) * 100
        stop = np.asarray(stop_arr, dtype=np.float64) * 100
        Other["TTLInfo"] = IntervalSet(start, stop, time_units=time_unit)

    if "ThousandFrames" in keys:
        keys.remove("ThousandFrames")
        data = Behav_data["ThousandFrames"]
        TF = {}
        Nb_session = len(data)
        Session_name = list(Epoch["Session"].keys())

        for n in range(Nb_session):
            # Safe parsing for array profiles nested deep inside a cell list
            session_data = data[n]
            if isinstance(session_data, np.ndarray) and session_data.dtype == object:
                session_data = (
                    session_data.item() if session_data.ndim == 0 else session_data[0]
                )

            data_temp = session_data["tsd"]
            if isinstance(data_temp, np.ndarray) and data_temp.dtype == object:
                data_temp = data_temp.item() if data_temp.ndim == 0 else data_temp[0]

            t_raw = data_temp["t"]
            t_arr = np.atleast_1d(np.array(t_raw).squeeze())
            if t_arr.dtype == object and t_arr.size > 0:
                t_arr = t_arr.item() if t_arr.ndim == 0 else t_arr[0]

            t = np.asarray(t_arr, dtype=np.float64) * 100

            if n < len(Session_name):
                lbl = Session_name[n]
            else:
                lbl = f"Session_{n + 1}"

            TF[lbl] = Ts(t, time_units=time_unit)
        Other["ThousandFrames"] = TF

    if "GotFrame" in keys:
        keys.remove("GotFrame")

        gf_arr = np.atleast_1d(np.array(Behav_data["GotFrame"]).squeeze())
        if gf_arr.dtype == object and gf_arr.size > 0:
            gf_arr = gf_arr.item() if gf_arr.ndim == 0 else gf_arr[0]

        GF = np.transpose(gf_arr.astype(bool))
        t = None
        for k in ["X", "x", "Xpos", "pos"]:
            if k in Tracking:
                t = Tracking[k].times()
                break
        if t is not None:
            Other["GotFrame"] = Tsd(t, GF, time_units=time_unit)

    ZI_keys = [key for key in keys if "ZoneIndices" in key]
    for key in ZI_keys:
        keys.remove(key)
        Z_temp = Behav_data[key]

        # Handle cases where ZoneIndices array is inside an object array block
        if isinstance(Z_temp, np.ndarray) and Z_temp.dtype == object:
            Z_temp = Z_temp.item() if Z_temp.ndim == 0 else Z_temp[0]

        Z = {}
        names = list(Z_temp.dtype.fields.keys())
        for n in names:
            val_arr = np.atleast_1d(np.array(Z_temp[n]).squeeze())
            if val_arr.dtype == object and val_arr.size > 0:
                val_arr = val_arr.item() if val_arr.ndim == 0 else val_arr[0]
            Z[n] = val_arr.tolist()
        Other[key] = Z

    for key in list(keys):
        Other[key] = Behav_data[key]
        keys.remove(key)

    return Other


# %% BehavResources loading


def Load_Behav(Behav_path: str, time_unit="us"):
    try:
        Behav_data = loadmat(Behav_path, squeeze_me=True)
    except FileNotFoundError:
        from os.path import join

        Behav_path = join(Behav_path, "behavResources.mat")
        Behav_data = loadmat(Behav_path, squeeze_me=True)

    # Initial keys cleanup
    keys = list(Behav_data.keys())
    for internal_key in ["__header__", "__version__", "__globals__"]:
        if internal_key in keys:
            keys.remove(internal_key)

    BehavRessources = {}

    # Sequential parsing of different data types
    BehavRessources["Tracking"] = _parse_tracking_data(Behav_data, keys, time_unit)
    BehavRessources["Epoch"] = _parse_epoch_data(Behav_data, keys, time_unit)
    BehavRessources["Other"] = _parse_other_data(
        Behav_data,
        keys,
        time_unit,
        BehavRessources["Tracking"],
        BehavRessources["Epoch"],
    )

    return BehavRessources


def _ensure_list(value):
    """Ensure value is a list for consistent processing."""
    if value is None:
        return []
    elif isinstance(value, (str, int, float)):
        return [value]
    elif isinstance(value, list):
        return value
    else:
        return [value]


def _restrict_by_group(df, filter_value):
    """Filter DataFrame by group."""
    filter_values = _ensure_list(filter_value)
    group_str = " + ".join(map(str, filter_values))
    print(f"Getting groups {group_str} from Dir")

    if "group" in df.columns:
        return df[df["group"].isin(filter_values)]

    group_columns = [
        col
        for col in df.columns
        if any(
            g in str(col).lower()
            for g in ["lfp", "neurons", "ecg", "ob_resp", "ob_gamma", "pfc"]
        )
    ]
    if group_columns:
        mask = pd.Series([False] * len(df))
        for group_col in group_columns:
            for filter_val in filter_values:
                col_mask = df[group_col].apply(
                    lambda x: _check_element_match(x, filter_val)
                )
                mask |= col_mask
        return df[mask]

    print("No group columns found")
    return pd.DataFrame()


def _check_element_match(cell_value, filter_val):
    """Helper to check if a filter value matches or exists inside a cell's object."""
    if hasattr(cell_value, "values") and not isinstance(
        cell_value, (pd.Series, pd.DataFrame)
    ):
        arr = cell_value.values
        return np.any(arr == filter_val)

    # 2. Handle standard lists, tuples, or numpy arrays stored in the cell
    elif isinstance(cell_value, (list, tuple, np.ndarray)):
        return np.any(np.array(cell_value) == filter_val)

    # 3. Handle standard scalar fallback
    try:
        return cell_value == filter_val
    except Exception:
        return False


def _restrict_by_nmice(df, filter_value):
    """Filter DataFrame by mouse numbers."""
    filter_values = _ensure_list(filter_value)
    mice_str = ", ".join(map(str, filter_values))
    print(f"Getting Mice {mice_str} from Dir")

    mouse_names = [f"Mouse{str(num).zfill(3)}" for num in filter_values]

    if "name" in df.columns:
        mask = df["name"].isin(mouse_names)
        filtered_df = df[mask]
        found_mice = filtered_df["name"].unique()
        for name in mouse_names:
            if name not in found_mice:
                print(f"No {name} in Dir")
        return filtered_df

    print("No 'name' column found")
    return pd.DataFrame()


def _restrict_by_session(df, filter_value):
    """Filter DataFrame by session name."""
    filter_values = _ensure_list(filter_value)
    session_str = " + ".join(filter_values)
    print(f"Getting Session {session_str} from Dir")

    if "Session" in df.columns:
        mask = pd.Series([False] * len(df))
        for session_name in filter_values:
            mask |= df["Session"].astype(str).str.contains(session_name)
        filtered_df = df[mask]
        if filtered_df.empty:
            for session_name in filter_values:
                print(f"Session {session_name} is empty")
        return filtered_df

    print("No 'Session' column found")
    return pd.DataFrame()


def _restrict_by_treatment(df, filter_value):
    """Filter DataFrame by treatment."""
    filter_values = _ensure_list(filter_value)
    treatment_str = " + ".join(filter_values)
    print(f"Getting Treatments {treatment_str} from Dir")

    if "Treatment" in df.columns:
        filtered_df = df[df["Treatment"].isin(filter_values)]
        found_treatments = filtered_df["Treatment"].unique()
        for missing in [t for t in filter_values if t not in found_treatments]:
            print(f"Treatment {missing} is empty")
        return filtered_df

    print("No 'Treatment' column found")
    return pd.DataFrame()


def restrict_path_for_experiment(
    Dir: Union[Dict[str, Any], pd.DataFrame],
    filter_type: str,
    filter_value: Union[str, List, int],
) -> pd.DataFrame:
    """
    Python equivalent of RestrictPathForExperiment MATLAB function.
    """
    # Convert input to DataFrame if it's a dictionary
    df = dict_to_dataframe(Dir) if isinstance(Dir, dict) else Dir.copy()

    # Handle 'all' cases
    if filter_type == "all" or filter_value == "all" or filter_value is None:
        return df

    # Dispatch to appropriate filter helper
    filter_map = {
        "Group": _restrict_by_group,
        "nMice": _restrict_by_nmice,
        "Session": _restrict_by_session,
        "Treatment": _restrict_by_treatment,
    }

    if filter_type not in filter_map:
        raise ValueError(
            f"filter_type must be one of {list(filter_map.keys())} or 'all'"
        )

    filtered_df = filter_map[filter_type](df, filter_value)

    return filtered_df.reset_index(drop=True)


def dict_to_dataframe(Dir: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert dictionary structure from path_for_experiments_erc to pandas DataFrame.

    Args:
        Dir: Dictionary containing experiment information

    Returns:
        pandas DataFrame with experiments as rows and attributes as columns
    """
    # Handle empty dictionary
    if not Dir or "path" not in Dir:
        return pd.DataFrame()

    # Get the number of experiments
    n_experiments = len(Dir["path"]) if Dir["path"] else 0

    if n_experiments == 0:
        return pd.DataFrame()

    # Initialize DataFrame dictionary
    df_dict = {}

    # Handle basic fields
    basic_fields = ["path", "name", "manipe"]
    for field in basic_fields:
        if field in Dir and Dir[field]:
            df_dict[field] = Dir[field][:n_experiments]
        else:
            df_dict[field] = [None] * n_experiments

    # Handle optional fields
    optional_fields = [
        "CorrecAmpli",
        "Session",
        "delay",
        "date",
        "Treatment",
        "expe_info",
        "exp_index",
        "results",
        "network_path",
    ]
    for field in optional_fields:
        if field in Dir and Dir[field]:
            # Ensure the field has the right length
            field_data = Dir[field]
            if len(field_data) >= n_experiments:
                df_dict[field] = field_data[:n_experiments]
            else:
                # Pad with None if shorter
                df_dict[field] = field_data + [None] * (n_experiments - len(field_data))
        else:
            df_dict[field] = [None] * n_experiments

    # Handle group field (can be dictionary or list)
    if "group" in Dir and Dir["group"]:
        if isinstance(Dir["group"], dict):
            # Group is a dictionary with keys like 'LFP', 'Neurons', etc.
            for group_key, group_values in Dir["group"].items():
                if (
                    isinstance(group_values, list)
                    and len(group_values) >= n_experiments
                ):
                    df_dict[f"group_{group_key}"] = group_values[:n_experiments]
                else:
                    df_dict[f"group_{group_key}"] = [None] * n_experiments
        else:
            # Group is a simple list
            if len(Dir["group"]) >= n_experiments:
                df_dict["group"] = Dir["group"][:n_experiments]
            else:
                df_dict["group"] = Dir["group"] + [None] * (
                    n_experiments - len(Dir["group"])
                )
    else:
        df_dict["group"] = [None] * n_experiments

    # Create DataFrame
    df = pd.DataFrame(df_dict)

    return df


def dataframe_to_dict(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Convert pandas DataFrame back to dictionary structure for compatibility.

    Args:
        df: pandas DataFrame with experiment data

    Returns:
        Dictionary structure compatible with original MATLAB format
    """
    if df.empty:
        return {"path": [], "name": [], "manipe": []}

    result = {}

    # Handle group columns
    group_columns = [col for col in df.columns if col.startswith("group_")]
    if group_columns:
        result["group"] = {}
        for col in group_columns:
            group_key = col.replace("group_", "")
            result["group"][group_key] = df[col].tolist()
    elif "group" in df.columns:
        result["group"] = df["group"].tolist()

    # Handle other columns
    for col in df.columns:
        if not col.startswith("group_"):
            result[col] = df[col].tolist()

    return result


def merge_path_for_experiment(*dfs: pd.DataFrame) -> pd.DataFrame:
    """
    Merge multiple experiment DataFrames into one.

    Args:
        *dfs: Variable number of DataFrames to merge

    Returns:
        Merged DataFrame
    """
    if not dfs:
        return pd.DataFrame()

    # Concatenate all DataFrames
    merged_df = pd.concat(dfs, ignore_index=True)

    # Remove duplicates based on 'name' and 'path' if they exist
    if "name" in merged_df.columns and "path" in merged_df.columns:
        merged_df = merged_df.drop_duplicates(subset=["name", "path"])
    elif "name" in merged_df.columns:
        merged_df = merged_df.drop_duplicates(subset=["name"])

    return merged_df.reset_index(drop=True)


def intersect_path_for_experiment(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """
    Find intersection of two experiment DataFrames based on mouse names.

    Args:
        df1: First DataFrame
        df2: Second DataFrame

    Returns:
        DataFrame containing only common experiments
    """
    if df1.empty or df2.empty or "name" not in df1.columns or "name" not in df2.columns:
        return pd.DataFrame()

    # Find common mouse names
    common_names = set(df1["name"]) & set(df2["name"])

    if not common_names:
        return pd.DataFrame()

    # Filter df1 to keep only common experiments
    result_df = df1[df1["name"].isin(common_names)].reset_index(drop=True)

    return result_df


# Updated path_for_experiments_erc to return DataFrame
def path_for_experiments_df(experiment_name: str, training_name: str) -> pd.DataFrame:
    """
    Modified version of path_for_experiments_erc that returns a DataFrame directly.

    Args:
        experiment_name: Name of the experiment type
        training_name: Name of the training session if it occurred

    Returns:
        pandas DataFrame containing experiment information
    """
    # This would use the original function and convert to DataFrame
    # For now, assuming the original function exists
    try:
        Dir = path_for_experiments(
            experiment_name=experiment_name, training_name=training_name
        )
        df = dict_to_dataframe(Dir)
        df["nameExp"] = training_name
        return df
    except ImportError:
        print("Original path_for_experiments_erc function not available")
        return pd.DataFrame()


class Mouse_Results(Params, PaperFigures, SpatialConstraintsMixin):
    """
    Class to handle results for a specific mouse in an experiment.
    It will load the directory structure and parse all available windows.

    args:
    -------
        Dir: pd.DataFrame containing the directory structure of n_experiment
        mouse_name: str, name of the mouse (e.g., 'Mouse245')
        manipe: str, manipulation type (e.g., 'SubMFB', 'SubPAG')
        nameExp: str, name of the experiment (e.g., 'current', 'final_results', 'LossAndDirection...')
        full_path: str, full path to the experiment directory (optional, if not provided it will be found automatically)

    Returns:
        None

    This class is used to store and manage results related to a specific mouse.
    """

    # Bypass Params __new__ to avoid unwanted initialization
    def __new__(cls, *args, **kwargs):
        # Completely bypass Params.__new__
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        """
        Initialize the Mouse_Results class.
        """
        self._parse_init_args(args, kwargs)

        # find all window directories in the results path
        self.find_window_size(**kwargs)
        self.parameters: Dict[str, Params] = dict()
        self.projects: Dict[str, Project] = dict()

        for i, winMS in enumerate(self.windows):
            print(f"Processing window {winMS} ms ({i + 1}/{len(self.windows)})")
            self._initialize_window(winMS, i, **kwargs)

        # Initialize PaperFigures and load trainers if requested
        if kwargs.get("load_trainers_at_init", True):
            self.load_trainers(**kwargs)

        add_training = kwargs.get("add_training", True)
        add_full_pre = kwargs.get("add_full_pre", False)
        PaperFigures.__init__(
            self,
            projectPath=self.Project,
            behaviorData=self.DataHelper.fullBehavior,
            bayes=self.bayes if hasattr(self, "bayes") else None,
            bayesMatrices=self.bayesMatrices
            if hasattr(self, "bayes_matrices")
            else None,
            l_function=self.l_function,
            timeWindows=self.windows_values,
            phase=self.phase,
            verbose=self.verbose,
            add_training=add_training,
            add_full_pre=add_full_pre,
            grid_size=self.Params.GaussianGridSize,
            maze_params=self.Linearizer.maze_params,
            sleep=kwargs.get("sleep", False),
        )

    def _parse_init_args(self, args, kwargs):
        """Extracts and validates core attributes from args and kwargs."""
        for key, value in kwargs.items():
            if hasattr(self, key) or callable(getattr(self, key, None)):
                continue
            setattr(self, key, value)

        args_list = list(args)
        Dir = args_list.pop(0) if args_list else kwargs.pop("Dir", None)
        mouse_name = args_list.pop(0) if args_list else kwargs.get("mouse_name", None)
        manipe = args_list.pop(0) if args_list else kwargs.get("manipe", None)
        manipe = manipe[:1].upper() + manipe[1:] if manipe else None

        exp_index = kwargs.get("exp_index", None)
        full_path = kwargs.get("full_path", "")
        phase = kwargs.get("phase", "pre")
        nameExp = kwargs.get("nameExp", "Network")
        target = kwargs.get("target", "pos")
        self.verbose = kwargs.get("verbose", True)

        if kwargs.get("deviceName") is not None:
            self.deviceName = kwargs["deviceName"]

        if any(v is None for v in [Dir, mouse_name, manipe, target, nameExp]):
            raise ValueError(
                "Dir, mouse_name, manipe, target, and nameExp are required"
            )

        self.Dir = Dir
        self.mouse_name = mouse_name
        self.manipe = manipe
        self.nameExp = nameExp
        self.target = target
        self.phase = phase
        self.which = kwargs.get("which", "all")
        self.exp_index = exp_index

        if full_path == "":
            self.find_path()
        else:
            self.path = full_path

        self.find_xml()
        self.folderResult = os.path.join(self.path, self.nameExp, "results")
        self.results = pd.DataFrame()

    def _initialize_window(self, winMS, i, **kwargs):
        """Loads or creates Project, Params and DataHelper for a given window."""
        self.projects[winMS] = Project(
            self.xml,
            windowSize=int(winMS) / 1000,
            **kwargs,
        )
        if i == 0:
            print(f"Initializing DataHelper for window {winMS} ms")
            self.data_helper = DataHelperClass(
                self.xml,
                mode="compare",
                windowSize=int(winMS) / 1000,
                **kwargs,
            )
            self._setup_main_window(winMS, **kwargs)
        else:
            self.parameters[winMS] = self._load_params_fallback(winMS, **kwargs)

    def _load_params_fallback(self, winMS, **kwargs):
        """Fallback to load Params from json or create new one."""
        params_path = os.path.join(self.folderResult, winMS, "params.json")
        if os.path.exists(params_path):
            print(f"Loading saved params from {params_path}")
            with open(params_path, "r") as f:
                saved_params = json.load(f)
            # Update kwargs with saved params if not already set
            for k, v in saved_params.items():
                if k not in kwargs and k != "windowSize":
                    kwargs[k] = v

        return Params(
            helper=self.data_helper,
            windowSize=int(winMS) / 1000,
            save_json=True,
            **kwargs,
        )

    def _setup_main_window(self, winMS, **kwargs):
        """Initializes linearizer and sets main window references."""
        self.linearizer = UMazeLinearizer(
            self.projects[winMS].folder,
            data_helper=self.data_helper,
            **kwargs,
        )
        self.linearizer.verify_linearization(
            self.data_helper.positions[:, :2] / self.data_helper.maxPos(),
            self.projects[winMS].folder,
        )

        self.l_function = (
            self.linearizer.pykeops_linearization
            if kwargs.get("keops_linearization", False)
            else self.cpu_linearization
        )

        self.data_helper.get_true_target(
            windowSizeMS=int(winMS),
            l_function=self.l_function,
            in_place=True,
            show=kwargs.get("show", False),
        )

        if winMS not in self.parameters:
            self.parameters[winMS] = self._load_params_fallback(winMS, **kwargs)

        # Set main references to the first processed window
        self.DataHelper = self.data_helper
        self.Params = self.parameters[winMS]
        self.Project = self.projects[winMS]
        self.Linearizer = self.linearizer

        # Initialize base Params class
        Params.__init__(
            self,
            helper=self.DataHelper,
            windowSize=int(winMS) / 1000,
            **kwargs,
        )
        print(self)

    def cpu_linearization(self, x):
        self.windows[0]
        return self.linearizer.apply_linearization(x, keops=False)

    def __getstate__(self):
        """
        Custom getstate method to avoid pickling issues with certain attributes.
        This is necessary for compatibility with multiprocessing and other serialization methods.
        """
        state = self.__dict__.copy()
        # Remove attributes that cannot be pickled or are not needed for serialization (too big)
        state.pop("ann", None)
        state.pop("bayes", None)
        state.pop("bayes_matrices", None)
        return state

    def __setstate__(self, state):
        """
        Custom setstate method to restore the object state.
        This is necessary for compatibility with multiprocessing and other serialization methods.
        """
        self.__dict__.update(state)

    def to_pickle(cls, path: str):
        """
        Save Mouse_Results object to a pickle file.

        Args:
            obj: Mouse_Results object to save

        """

        with open(path, "wb") as f:
            pickle.dump(cls, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Mouse_Results object saved to {path}")

    @classmethod
    def from_pickle(cls, path: str, load_trainers: bool = True):
        """
        Load Mouse_Results object from a pickle file.

        Args:
            path: Path to the pickle file
            load_trainers: Whether to load trainers after loading the object

        Returns:
            Mouse_Results object
        """
        import dill as pickle

        with open(path, "rb") as f:
            obj = pickle.load(f)

        if load_trainers:
            cls._load_trainers_after_load(obj)

        print(f"Mouse_Results object loaded from {path}")
        return obj

    def _load_trainers_after_load(self):
        """
        Static method to load trainers after loading the Mouse_Results pickle.
        This is necessary because the trainers are not pickled.
        """
        state = self.__getstate__()
        # If the selfect has a load_trainers method, call it
        if hasattr(self, "load_trainers"):
            self.which = state.pop("which", "both")
            keys_to_pop = [
                "deviceName",
                "phase",
                "isTransformer",
                "linearizer",
                "behaviorData",
                "alpha",
                "transform_w_log",
                "denseweight",
                "projectPath",
            ]
            for key in keys_to_pop:
                # Remove keys that may not exist in the state
                state.pop(key, None)
            # Reinitialize attributes that were removed in getstate
            self.load_trainers(which=self.which, **state)

            print("Trainers loaded after pickle load.")

    def find_path(self):
        conditions = (
            self.Dir.name.str.lower().str.contains(self.mouse_name.lower())
        ) & (self.Dir.manipe.str.lower().str.contains(self.manipe.lower()))

        if not conditions.any():
            raise ValueError(
                f"No path found for mouse {self.mouse_name} with manipulation {self.manipe}."
            )

        has_exp_index = (
            self.exp_index is not None
            and not (isinstance(self.exp_index, float) and np.isnan(self.exp_index))
            and int(self.exp_index) > 0
        )

        if has_exp_index:
            target_exp = int(self.exp_index)
            exp_col = pd.to_numeric(self.Dir.exp_index, errors="coerce")
            path_matches = self.Dir.path.str.contains(
                rf"exp{target_exp}(?:/|$)", case=False, regex=True
            )
            suppl_conditions = path_matches | (exp_col == target_exp)

            print(
                f"Using exp_index {target_exp} to filter paths for mouse {self.mouse_name}"
            )
            conditions = conditions & suppl_conditions

            if conditions.sum() == 0:
                raise ValueError(
                    f"No path found for mouse {self.mouse_name} with manipulation {self.manipe} and exp_index {target_exp}."
                )
            elif conditions.sum() > 1:
                raise ValueError(
                    f"Multiple paths found for mouse {self.mouse_name} with manipulation {self.manipe} and exp_index {target_exp}. Please check the exp_index value and choose one of the following paths:\n{self.Dir[conditions][['path']].to_string()}"
                )
        elif conditions.sum() > 1:
            manipe_in_path = self.Dir[conditions].path.str.contains(
                self.manipe, case=False
            )
            # also check if we can get a total match between dir.manipe and self.manipe, if so we can use that as a condition
            exact_manipe_match = (
                self.Dir[conditions].manipe.str.lower() == self.manipe.lower()
            )
            if exact_manipe_match.sum() == 1:
                conditions = conditions & exact_manipe_match
            elif manipe_in_path.sum() == 1:
                conditions = conditions & manipe_in_path
            else:
                raise ValueError(
                    f"Multiple paths found for mouse {self.mouse_name} with manipulation {self.manipe}. Please specify exp_index to disambiguate and choose one of the following paths:\n{self.Dir[conditions][['path']].to_string()}"
                )

        if hasattr(self.Dir, "to_pandas"):
            Dir = self.Dir.to_pandas()
            conditions = conditions.to_pandas()
        else:
            Dir = self.Dir
        self.path = Dir[conditions].iloc[0].path
        self.network_path = Dir[conditions].iloc[0].network_path
        self.subDir = Dir[conditions]
        print(f"Path for {self.mouse_name} found: {self.path}")

    def find_xml(self):
        """
        Find the XML file for the mouse in the experiment directory.
        This is used to load the DataHelper object.
        """
        import fnmatch

        xml_file = None
        for pattern in [
            "*SpikeRef*.xml",
            f"*{os.path.basename(self.path)[:4]}*.xml",
            f"*{self.mouse_name}*.xml",
            "*amplifier*.xml",
            "*.xml",
        ]:
            xml_file = next(
                (
                    os.path.join(self.path, f)
                    for f in os.listdir(self.path)
                    if f.endswith(".xml")
                    and not (f.endswith("_fil.xml") or "filtered" in f)
                    and fnmatch.fnmatch(f, pattern)
                ),
                None,
            )
            if xml_file:
                self.xml = xml_file
                return xml_file

    def find_window_size(self, **kwargs):
        if not os.path.isdir(self.folderResult):
            raise FileNotFoundError(f"Results path {self.folderResult} does not exist.")
        windows = kwargs.get("windows", None)
        # convert to strings if windows is a list of integers
        if isinstance(windows, list):
            windows = [str(window) for window in windows]

        if windows is None:
            warn(
                f"No windows specified for {self.mouse_name}. Searching for available windows in {self.folderResult}. Got kwargs {kwargs}."
            )
            self.windows = [
                str(d)
                for d in os.listdir(self.folderResult)
                if os.path.isdir(os.path.join(self.folderResult, d))
            ]
            if not self.windows:
                raise ValueError(
                    f"No windows found in {self.folderResult} for {self.mouse_name}."
                )
        else:
            self.windows = windows
            if not isinstance(self.windows, list):
                self.windows = [str(self.windows)]

        # to be in dir you need to have a folder named + at least one csv file inside
        in_dir = [
            os.path.isdir(os.path.join(self.folderResult, d))
            and os.path.isfile(
                os.path.join(self.folderResult, d, "posIndex_training.csv")
            )
            for d in self.windows
        ]
        if not all(in_dir) and not kwargs.get("force_windows", False):
            warn(
                f"Some specified windows not found in {self.folderResult} for {self.mouse_name}:{[w for w, exists in zip(self.windows, in_dir) if not exists]}. Fixing..."
            )
            self.windows = [w for w, exists in zip(self.windows, in_dir) if exists]
        else:
            self.windows = [
                w for w in self.windows if w in os.listdir(self.folderResult)
            ]

        # order windows by their name (assuming they are named only with a number)
        self.windows.sort(key=lambda x: int(x))
        # convert windows str to int
        self.windows_values = [int(window) for window in self.windows]
        print(f"Windows found for {self.mouse_name}: {self.windows}")

    def __repr__(self):
        return f"Mouse_Results(mouse_name={self.mouse_name}, manipe={self.manipe}, name_exp={self.nameExp}, target={self.target}, phase={self.phase}, path={self.path}, windows={self.windows})"

    def __str__(self):
        return (
            f"{'M' + self.mouse_name:=^50}\n"
            f"Mouse_Results for {self.mouse_name} ({self.manipe})\n"
            f"Experiment: {self.nameExp}\n"
            f"Target: {self.target}\n"
            f"Phase: {self.phase}\n"
            f"Path: {self.path}\n"
            f"Windows: {', '.join(self.windows)}"
            f"\n{'=' * 50}"
        )

    def load_trainers(self, which="both", **kwargs) -> Dict[int, Any]:
        """
        Load trainers for each window size.

        Parameters:
            which (str): Type of trainer to load ('ann', 'bayes', or 'both').
            **kwargs: Additional keyword arguments for trainer initialization such as:
                deviceName (str): Device to use for training ('gpu' or 'cpu').
                debug (bool): Whether to run in debug mode.

                Regarding the bayes trainer and DecoderConfig kwargs:
                    bandwidth (int): Bandwidth for the bayes trainer.
                    kernel (str): Kernel type for the bayes trainer.
                    maskingFactor (float): Masking factor for the bayes trainer.


        """
        from neuroencoders.fullEncoder.an_network import (
            LSTMandSpikeNetwork as NNTrainer,
        )
        from neuroencoders.simpleBayes.decode_bayes import DecoderConfig
        from neuroencoders.simpleBayes.decode_bayes import Trainer as BayesTrainer

        if hasattr(self, "deviceName"):
            deviceName = kwargs.pop("deviceName", self.deviceName)
        else:
            deviceName = kwargs.pop("deviceName", "cpu")

        if deviceName.lower() == "gpu" or deviceName.lower() == "cpu":
            from neuroencoders.utils.management import manage_devices

            self.deviceName = manage_devices(
                deviceName.upper(),
                set_memory_growth=kwargs.get("set_memory_growth", True),
            )
        else:
            self.deviceName = deviceName

        phase = kwargs.pop("phase", self.phase)
        isTransformer = kwargs.pop("isTransformer", self.Params.isTransformer)
        transform_w_log = kwargs.pop("transform_w_log", self.Params.transform_w_log)
        denseweight = kwargs.pop("denseweight", self.Params.denseweight)

        for i, winMS in enumerate(self.windows):
            if i == 0 and which.lower() in ["ann", "both"]:
                if not hasattr(self, "ann") or kwargs.get("redo", False):
                    max_nb_spikes = kwargs.pop("max_nb_spikes", None)

                    if max_nb_spikes is None:
                        warn(
                            f"max_nb_spikes is set to {get_max_nb_spikes(winMS)} for window {winMS}. You can change this by passing max_nb_spikes in kwargs."
                        )
                        max_nb_spikes = get_max_nb_spikes(winMS)

                    max_spikes_per_group = kwargs.pop("max_spikes_per_group", None)
                    self.ann = NNTrainer(
                        self.projects[winMS],
                        self.parameters[winMS],
                        deviceName=self.deviceName,
                        phase=phase,
                        isTransformer=isTransformer,
                        linearizer=self.linearizer,
                        behaviorData=self.data_helper.fullBehavior,
                        alpha=self.parameters[winMS].denseweightAlpha,
                        # we dont really care about the dynamic loss, but this way we load the training data in memory, with speedMask,
                        transform_w_log=transform_w_log,
                        denseweight=denseweight,
                        max_nb_spikes=max_nb_spikes,
                        max_spikes_per_group=max_spikes_per_group,
                        **kwargs,
                    )
            if i == 0 and which.lower() in ["bayes", "both"]:
                if (
                    not hasattr(self, "bayes")
                    or self.bayes is None
                    or kwargs.get("redo", False)
                ):
                    self.bayes_config = DecoderConfig(**kwargs)
                    if kwargs.get("bayes_project_path", None) is not None:
                        self.bayes_config.extra_kwargs["project_path"] = kwargs.get(
                            "bayes_project_path", None
                        )
                        print(
                            f"loading custom bayes project path from {self.bayes_config.extra_kwargs['project_path']}"
                        )
                        try:
                            project = Project.load(
                                os.path.join(
                                    self.bayes_config.extra_kwargs["project_path"],
                                    f"Project_{winMS}.pkl",
                                )
                            )
                        except (FileNotFoundError, AttributeError):
                            project = Project.load(
                                os.path.join(
                                    self.path,
                                    self.bayes_config.extra_kwargs["project_path"],
                                    f"Project_{winMS}.pkl",
                                )
                            )
                    else:
                        project = self.projects[winMS]
                    self.bayes = BayesTrainer(
                        project,
                        config=self.bayes_config,
                        phase=self.phase,
                        maze_params=self.data_helper.maze_coords,
                        data_helper=kwargs.pop("data_helper", self.data_helper),
                        **kwargs,
                    )
                    if kwargs.get("load_bayesMatrices", False):
                        try:
                            # allows to initialize bayes matrices if the pickle exists
                            self.bayesMatrices = self.bayes.train_order_by_pos(
                                self.data_helper.fullBehavior,
                                l_function=self.l_function,
                                **kwargs,
                            )
                        except (FileNotFoundError, AttributeError):
                            warn(
                                "You asked for bayes trainer, but no bayes matrices pickle was found."
                            )

    def load_results(
        self,
        winMS=None,
        redo=False,
        force=False,
        phase=None,
        which="both",
        show=False,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load results for the specified window size.

        Args:
            winMS (int): Window size in milliseconds. If None, loads results for all windows.
            redo (bool): If True, forces reloading results even if they already exist.
            force (bool): If True, it will train the model if it wasnt trained before.
            which (str): Type of trainer to use ('ann', 'bayes', or 'both').
        kwargs: Additional keyword arguments for result loading.
            such as:
                show (bool): Whether to print results.
                lossSelection (str): Loss selection value
                euclidean (bool): Whether to use Euclidean distance.
                deviceName (str): Device to use for training ('gpu' or 'cpu').

        Returns:
            pd.DataFrame: append to the DataFrame containing the results.
        """

        if phase is None:
            phase = self.phase

        if which.lower() in ["bayes", "both"]:
            if not hasattr(self, "bayes_matrices"):
                try:
                    with open(
                        os.path.join(
                            self.bayes.folderResult,
                            "bayesMatrices.pkl",
                        ),
                        "rb",
                    ) as f:
                        self.bayesMatrices = pickle.load(f)
                except (FileNotFoundError, AttributeError):
                    if not force:
                        raise ValueError(
                            "Bayes matrices not found, please run the bayes trainer first or force the training with `force = True`."
                        )
                    else:
                        self.load_trainers(which="bayes", **kwargs)
                        self.retrain(which="bayes", **kwargs)
                        with open(
                            os.path.join(
                                self.bayes.folderResult,
                                "bayesMatrices.pkl",
                            ),
                            "rb",
                        ) as f:
                            self.bayesMatrices = pickle.load(f)

        windows, winValues = self._select_window(winMS)
        # Load results for all windows
        for win, win_value in zip(windows, winValues):
            if which.lower() in ["ann", "both"]:
                if not redo:
                    try:
                        suffix = f"_{phase}" if phase is not None else ""
                        pd.read_csv(
                            os.path.expanduser(
                                os.path.join(
                                    self.folderResult,
                                    win,
                                    f"featureTrue{suffix}.csv",
                                )
                            )
                        ).values[:, 1:]
                    except FileNotFoundError:
                        self.load_trainers(which="ann", **kwargs)
                        self.ann.test(
                            self.data_helper.fullBehavior,
                            windowSizeMS=win_value,
                            phase=phase,
                            l_function=self.l_function,
                            **kwargs,
                        )
                else:
                    print(f"Force loading ann results for window {win}.")
                    self.load_trainers(which="ann", **kwargs)
                    try:
                        self.ann.test(
                            self.data_helper.fullBehavior,
                            windowSizeMS=win_value,
                            phase=phase,
                            l_function=self.l_function,
                            **kwargs,
                        )
                    except Exception:
                        if not force:
                            raise ValueError(
                                f"Results for window {win} not found. Please run the ANN trainer first or force the training with `force = True`."
                            )
                        else:
                            print(
                                f"Results for window {win} not found, forcing training."
                            )
                            self.retrain(which="ann", window=win, phase=phase, **kwargs)

                (mean_ann, select_ann, mean_lin_ann, select_lin_ann) = (
                    print_results.print_results(
                        self.folderResult,
                        windowSizeMS=win_value,
                        target=self.target,
                        phase=phase,
                        typeDec="NN",
                        training_data=self.ann.training_data,
                        l_function=self.l_function,
                        show=show,
                        **kwargs,
                    )
                )

            if which.lower() in ["bayes", "both"]:
                outputs = None
                if not redo:
                    try:
                        suffix = f"_{phase}" if phase is not None else ""
                        with open(
                            os.path.expanduser(
                                os.path.join(
                                    self.bayes.folderResult,
                                    win,
                                    f"bayes_decoding_results{suffix}.pkl",
                                )
                            ),
                            "rb",
                        ) as f:
                            outputs = pickle.load(f)
                    except FileNotFoundError:
                        self.load_trainers(which="bayes", **kwargs)
                        epochMask = get_epochs_mask(
                            behaviorData=self.data_helper.fullBehavior,
                            useTrain=phase != self.phase,
                            useTest=phase != "training",
                        )
                        timeStepPred = self.data_helper.fullBehavior["positionTime"][
                            epochMask
                        ]
                        outputs = self.bayes.test_as_NN(
                            self.data_helper.fullBehavior,
                            self.bayesMatrices,
                            timeStepPred,
                            windowSizeMS=win_value,
                            l_function=self.l_function,
                            useTrain=phase != self.phase,
                            useTest=phase != "training",
                            **kwargs,
                        )
                else:
                    print(f"Force loading bayesian results for window {win}.")
                    self.load_trainers(which="bayes", **kwargs)
                    epochMask = get_epochs_mask(
                        behaviorData=self.data_helper.fullBehavior,
                        useTrain=phase != self.phase,
                        useTest=phase != "training",
                    )
                    timeStepPred = self.data_helper.fullBehavior["positionTime"][
                        epochMask
                    ]
                    outputs = self.bayes.test_as_NN(
                        self.data_helper.fullBehavior,
                        self.bayesMatrices,
                        timeStepPred,
                        windowSizeMS=win_value,
                        l_function=self.l_function,
                        useTrain=phase != self.phase,
                        useTest=phase != "training",
                        **kwargs,
                    )

                (
                    mean_eucl_bayes,
                    select_lin_bayes,
                    mean_lin_bayes,
                    select_lin_bayes,
                ) = print_results.print_results(
                    self.bayes.folderResult,
                    typeDec="bayes",
                    results=outputs,
                    windowSizeMS=win_value,
                    target=self.target,
                    phase=phase,
                    show=show,
                    **kwargs,
                )

            # append those results to the results DataFrame
            results_dict = {"phase": [phase], "windowSizeMS": [win_value]}
            if which.lower() in ["ann", "both"]:
                results_dict.update(
                    {
                        "mean_ann": [mean_ann],
                        "select_ann": [select_ann],
                        "mean_lin_ann": [mean_lin_ann],
                        "select_lin_ann": [select_lin_ann],
                    }
                )

            if which.lower() in ["bayes", "both"]:
                results_dict.update(
                    {
                        "mean_eucl_bayes": [mean_eucl_bayes],
                        "select_lin_bayes": [select_lin_bayes],
                        "mean_lin_bayes": [mean_lin_bayes],
                    }
                )
            if self.results.empty:
                self.results = pd.DataFrame(results_dict)

            else:
                self.results = pd.concat(
                    [
                        self.results,
                        pd.DataFrame(results_dict),
                    ],
                    ignore_index=True,
                )

        return self.results

    def show_results(self, winMS=None, phase=None, **kwargs):
        if winMS is None:
            self.windows[-1]
            winMS = self.windows_values[-1]
        else:
            idx = self.windows_values.index(winMS)
            self.windows[idx]

        if phase is None:
            phase = self.phase

        print_results.print_results(
            self.folderResult,
            windowSizeMS=winMS,
            target=kwargs.pop("target", self.target),
            phase=phase,
            training_data=self.ann.training_data,
            l_function=self.l_function,
            **kwargs,
        )

    def init_plotter(self, winMS=None, **kwargs):
        """
        Initialize the plotter for the specified window size.
        """
        which = kwargs.get("which", "ann")
        if winMS is None:
            self.windows[-1]
            winMS = self.windows_values[-1]

        idWindow = self.timeWindows.index(int(winMS))
        self.windows[idWindow]

        phase = kwargs.get("phase", self.phase)
        phase = (
            "_" + phase if phase is not None and not phase.startswith("_") else phase
        )

        from neuroencoders.importData.gui_elements import AnimatedPositionPlotter

        data_helper = kwargs.pop("data_helper", None)
        if data_helper is None:
            data_helper = self.data_helper

        positions_from_NN = kwargs.pop("positions_from_NN", None)
        if positions_from_NN is None:
            if which.lower() == "bayes":
                positions_from_NN = self.resultsBayes_phase[phase]["featureTrue"][
                    idWindow
                ]
            else:
                positions_from_NN = self.resultsNN_phase[phase]["featureTrue"][idWindow]
            if positions_from_NN is None:
                raise ValueError(
                    f"True positions not found in resultsNN_phase[{phase}]. Please run load_results first."
                )

        predicted = kwargs.pop("predicted", None)
        if predicted is None:
            if which.lower() == "bayes":
                predicted = self.resultsBayes_phase[phase]["featurePred"][idWindow]
            else:
                predicted = self.resultsNN_phase[phase]["featurePred"][idWindow]

        speedMaskArray = kwargs.pop("speedMaskArray", None)
        if speedMaskArray is None and kwargs.get("useSpeedMask", False):
            speedMaskArray = self.resultsNN_phase[phase]["speedMask"][idWindow]
        speedMaskArray_for_dim = self.resultsNN_phase[phase]["speedMask"][idWindow]

        prediction_time = kwargs.pop("prediction_time", None)
        if prediction_time is None:
            if which.lower() == "bayes":
                prediction_time = self.resultsBayes_phase[phase]["times"][idWindow]
            else:
                prediction_time = self.resultsNN_phase[phase]["times"][idWindow]

        posIndex = kwargs.pop("posIndex", None)
        if posIndex is None:
            posIndex = self.resultsNN_phase[phase]["posIndex"][idWindow]

        blit = kwargs.pop("blit", True)
        predicted_logits = None
        if kwargs.get("plot_heatmap", False):
            if which.lower() == "ann":
                self.load_trainers(which="ann", **kwargs)
                if (
                    getattr(self.ann.params, "GaussianHeatmap", False)
                    and kwargs.get("predicted_heatmap", None) is None
                    and kwargs.get("plot_heatmap", False)
                ):
                    try:
                        self.load_data(
                            load_pickle=True,
                            keys_to_load=["logits_hw"],
                        )
                        predicted_logits = self.resultsNN_phase_pkl[phase]["logits_hw"][
                            idWindow
                        ]
                    except (AttributeError, KeyError, TypeError):
                        if phase not in self.resultsNN_phase_pkl:
                            self.resultsNN_phase_pkl[phase] = {}
                        try:
                            h5_file = os.path.join(
                                self.projectPath.experimentPath,
                                "results",
                                str(winMS),
                                f"decoding_results{phase}.h5",
                            )
                            npz_file = os.path.join(
                                self.projectPath.experimentPath,
                                "results",
                                str(winMS),
                                f"decoding_results{phase}.pkl",
                            )
                            pkl_file = os.path.join(
                                self.projectPath.experimentPath,
                                "results",
                                str(winMS),
                                f"decoding_results{phase}.pkl",
                            )
                            if os.path.exists(h5_file):
                                with h5py.File(h5_file, "r") as f:
                                    predicted_logits = f["logits_hw"][:]
                            elif os.path.exists(npz_file):
                                with np.load(npz_file, allow_pickle=True) as loaded_npz:
                                    predicted_logits = loaded_npz["logits_hw"]
                            elif os.path.exists(pkl_file):
                                with open(
                                    pkl_file,
                                    "rb",
                                ) as f:
                                    results = pickle.load(f)
                                    for key in results.keys():
                                        if (
                                            not isinstance(
                                                self.resultsNN_phase_pkl[phase][key],
                                                list,
                                            )
                                            or key
                                            not in self.resultsNN_phase_pkl[phase]
                                        ):
                                            self.resultsNN_phase_pkl[phase][key] = []
                                        if idWindow == len(
                                            self.resultsNN_phase_pkl[phase][key]
                                        ):
                                            self.resultsNN_phase_pkl[phase][key].append(
                                                results[key]
                                            )
                                        if (
                                            self.resultsNN_phase_pkl[phase][key][
                                                idWindow
                                            ]
                                            is None
                                        ):
                                            self.resultsNN_phase_pkl[phase][key][
                                                idWindow
                                            ] = results[key]
                            else:
                                raise FileNotFoundError(
                                    f"No decoding_results{phase}.pkl or .npz found for window {winMS}."
                                )

                                predicted_logits = self.resultsNN_phase_pkl[phase][
                                    "logits_hw"
                                ][idWindow]
                            kwargs["predicted_heatmap"] = predicted_logits
                        except FileNotFoundError:
                            print(
                                f"No decoding_results{phase}.pkl found for window {winMS}."
                            )
                            self.ann.params.GaussianHeatmap = False
                            kwargs["predicted_heatmap"] = None
                            kwargs["plot_heatmap"] = False
                            predicted_logits = None
                    if predicted_logits is not None:
                        try:
                            predicted_probs = (
                                self.ann.GaussianHeatmap.decode_and_uncertainty(
                                    predicted_logits, return_probs=True
                                )[-1].numpy()
                            )
                        except Exception:
                            self.load_trainers(which="ann")
                            predicted_probs = (
                                self.ann.GaussianHeatmap.decode_and_uncertainty(
                                    predicted_logits, return_probs=True
                                )[-1].numpy()
                            )

                kwargs["predicted_heatmap"] = predicted_probs
            else:
                try:
                    predicted_map = self.resultsBayes_phase_pkl[phase]["probaMaps"][
                        idWindow
                    ]
                    predicted_heatmap = np.array(predicted_map)
                    kwargs["predicted_heatmap"] = predicted_heatmap
                except (AttributeError, KeyError, TypeError):
                    if phase not in self.resultsBayes_phase_pkl:
                        self.resultsBayes_phase_pkl[phase] = {}
                    try:
                        with open(
                            os.path.join(
                                self.projectPath.experimentPath,
                                "results",
                                str(winMS),
                                f"bayes_decoding_results{phase}.pkl",
                            ),
                            "rb",
                        ) as f:
                            results = pickle.load(f)

                            for key in results.keys():
                                if (
                                    not isinstance(
                                        self.resultsBayes_phase_pkl[phase][key], list
                                    )
                                    or key not in self.resultsBayes_phase_pkl[phase]
                                ):
                                    self.resultsBayes_phase_pkl[phase][key] = []
                                if idWindow == len(
                                    self.resultsBayes_phase_pkl[phase][key]
                                ):
                                    self.resultsBayes_phase_pkl[phase][key].append(
                                        results[key]
                                    )
                                if (
                                    self.resultsBayes_phase_pkl[phase][key][idWindow]
                                    is None
                                ):
                                    self.resultsBayes_phase_pkl[phase][key][
                                        idWindow
                                    ] = results[key]
                        predicted_map = self.resultsBayes_phase_pkl[phase]["probaMaps"][
                            idWindow
                        ]
                        predicted_heatmap = np.array(predicted_map)
                        kwargs["predicted_heatmap"] = predicted_heatmap
                    except FileNotFoundError:
                        print(
                            f"No bayes_decoding_results{phase}.pkl found for window {winMS}."
                        )
                        kwargs["predicted_heatmap"] = None
                        kwargs["plot_heatmap"] = False
                        predicted_probs = None

        predicted_heatmap = kwargs.pop("predicted_heatmap", None)
        if not kwargs.get("plot_heatmap", False):
            predicted_heatmap = None

        if which.lower() == "bayes":
            data_helper.target = "pos"  # for now we did not try anything else

        plotter = AnimatedPositionPlotter(
            data_helper=data_helper,
            positions_from_NN=positions_from_NN,
            predicted=predicted,
            speedMaskArray=speedMaskArray,
            prediction_time=prediction_time,
            posIndex=posIndex,
            predicted_heatmap=predicted_heatmap,
            optional_predicted_dim=speedMaskArray_for_dim,
            blit=blit,
            l_function=kwargs.pop("l_function", self.l_function),
            network_path=kwargs.pop("network_path", self.network_path),
            **kwargs,
        )
        return plotter

    def show_movie(self, winMS=None, **kwargs):
        """
        Show the animated position plotter for the specified window size.
        Available kwargs are for figsaving, and FuncAnimation parameters such as:
            colormap: Colormap for direction coding (default: 'hsv')
            alpha_trail_line: Transparency for trail lines (default: 0.6)
            alpha_trail_points: Transparency for trail points (default: 0.95)
            alpha_delta_line: Transparency for delta line (default: 0.6)
            pair_points: Whether to pair predicted and true points (default: False)
            binary_colors: Use binary coloring (auto-detected if None)
            shock_color: Color for shock zone direction (1 values, default: 'hotpink')
            safe_color: Color for safe zone direction (0 values, default: 'cornflowerblue')
            hlines: List of y-values for horizontal lines (default: None)
            vlines: List of x-values for vertical lines (default: None)
            line_colors: Color(s) for reference lines (default: 'black')
            line_styles: Style(s) for reference lines (default: '--')
            line_widths: Width(s) for reference lines (default: 1.0)
            line_alpha: Transparency for reference lines (default: 0.7)
            custom_lines: List of line segments as [(x1,y1), (x2,y2), ...] or numpy array (default: None)
            custom_line_colors: Color(s) for custom lines (default: 'black')
            custom_line_styles: Style(s) for custom lines (default: '-')
            custom_line_widths: Width(s) for custom lines (default: 2.0)
            custom_line_alpha: Transparency for custom lines (default: 0.8)
            with_ref_bg: Whether to use a reference background image (default: True)
        """
        block = kwargs.pop("block", True)
        plotter = self.init_plotter(winMS, **kwargs)
        plotter.show(
            block=block,
            show=True,
            **kwargs,
        )

    def render_frame_static(self, frame: int, winMS=None, **kwargs):
        """
        Render a single frame for the animated position plotter.

        Args:
            frame_idx (int): Index of the frame to render.
            **kwargs: Additional keyword arguments for rendering.

        Returns:
            None
        """
        setup_plot = kwargs.pop("setup_plot", True)
        # as we never call the show method, we need to setup the plot here with the correct kwargs
        plotter = self.init_plotter(winMS, setup_plot=setup_plot, **kwargs)
        # we need to initialize one plotter per frame to avoid issues with joblib/multiprocessing in the future.
        plotter.animate_frame(frame=frame, **kwargs)

    @timing
    def save_video_frame_linearly(self, winMS=None, output_dir=None, **kwargs):
        """
        Save video frames for the specified window size using a simple loop.
        """

        from tqdm import tqdm

        if winMS is None:
            winMS = self.windows_values[-1]

        if output_dir is None:
            output_dir = os.path.join(self.folderResult, str(winMS), "video_frames")

        os.makedirs(output_dir, exist_ok=True)

        phase = kwargs.get("phase", self.phase)
        kwargs["output_dir"] = output_dir
        kwargs["setup_plot"] = (
            True  # Ensure setup_plot is True for worker initialization
        )
        kwargs["init_animation"] = True  # Ensure animation is initialized
        force = kwargs.get("force", False)

        init_plotter = self.init_plotter(winMS, **kwargs)
        total_frames = init_plotter.total_frames

        i = 5
        save_path = os.path.join(init_plotter.output_dir, f"frame_{i:09d}.png")
        if not os.path.exists(save_path):
            try:
                print("🚀 Using linear loop for rendering")

                for i in tqdm(
                    range(total_frames), desc="Rendering frames", unit="frame"
                ):
                    if i > 10 and kwargs.get("debug", False):
                        break  # DEBUG LIMIT TO 100 FRAMES
                    save_path = os.path.join(
                        init_plotter.output_dir, f"frame_{i:09d}.png"
                    )
                    init_plotter.animate_frame(i, **kwargs, save_path=save_path)
            except Exception as e:
                print("❌ Error during frame rendering:", e)
                if not force:
                    raise e
                else:
                    print("⚠️ Continuing despite the error due to force=True.")

        if kwargs.get("auto_encode", True):
            print("🎬 Encoding video with ffmpeg...")

            input_pattern = os.path.join(output_dir, "frame_%09d.png")
            video_name = kwargs.get(
                "video_name",
                f"mouse_{self.mouse_name}_win_{winMS}_phase_{phase}.mp4",
            )
            ffmpeg_path = kwargs.get("ffmpeg_path", "ffmpeg")  # Default to 'ffmpeg'
            output_video_path = (
                os.path.join(output_dir, video_name)
                if kwargs.get("video_path", None) is None
                else kwargs.get("video_path")
            )

            ffmpeg_cmd = f'{ffmpeg_path} -y -framerate 60 -i "{input_pattern}" -c:v libx264 -preset medium -crf 16 -pix_fmt yuv420p -g 40 -keyint_min 40 -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2" "{output_video_path}"'

            import subprocess

            try:
                subprocess.run(ffmpeg_cmd, shell=True, check=True)
                print(f"✅ Video saved to {output_video_path}")
            except subprocess.CalledProcessError as e:
                print("❌ ffmpeg encoding failed:", e)

            if kwargs.get("remove_frames", True):
                print("🗑️ Removing temporary frame files...")
                for i in range(total_frames):
                    frame_path = os.path.join(output_dir, f"frame_{i:09d}.png")
                    if os.path.exists(frame_path):
                        os.remove(frame_path)
                print("✅ Temporary frames removed.")

    @timing
    def save_video_frame_with_pool(self, winMS=None, output_dir=None, **kwargs):
        """
        Save video frames for the specified window size using multiprocessing.Pool for parallel processing.
        """

        from multiprocessing import Pool

        from tqdm import tqdm

        if winMS is None:
            winMS = self.windows_values[-1]

        if output_dir is None:
            output_dir = os.path.join(self.folderResult, winMS, "video_frames")

        os.makedirs(output_dir, exist_ok=True)

        if not kwargs.get("skip_frame_rendering", True):
            # We prepare a dummy to get frame count
            init_plotter = self.init_plotter(winMS, output_dir=output_dir, **kwargs)
            total_frames = init_plotter.total_frames

            kwargs["output_dir"] = output_dir
            kwargs["setup_plot"] = (
                True  # Ensure setup_plot is True for worker initialization
            )
            kwargs["init_animation"] = True  # Ensure animation is initialized

            print("🚀 Using multiprocessing.Pool for rendering")

            # with get_context("spawn").Pool(
            with Pool(
                initializer=_init_worker_plotter, initargs=(self, winMS, kwargs)
            ) as pool:
                list(
                    tqdm(
                        pool.imap(_render_frame_worker, range(total_frames)),
                        total=total_frames,
                        desc="Rendering frames",
                    )
                )

        if kwargs.get("auto_encode", False):
            print("🎬 Encoding video with ffmpeg...")

            input_pattern = os.path.join(output_dir, "frame_%04d.png")
            video_name = kwargs.get(
                "video_name",
                f"mouse_{self.mouse_name}_win_{winMS}_phase_{self.phase}.mp4",
            )
            ffmpeg_path = kwargs.get("ffmpeg_path", "ffmpeg")  # Default to 'ffmpeg'
            output_video_path = (
                os.path.join(output_dir, video_name)
                if kwargs.get("video_path", None) is None
                else kwargs.get("video_path")
            )

            ffmpeg_cmd = f'{ffmpeg_path} -y -framerate 20 -i "{input_pattern}" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -g 40 -keyint_min 40 -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2" "{output_video_path}"'

            import subprocess

            try:
                subprocess.run(ffmpeg_cmd, shell=True, check=True)
                print(f"✅ Video saved to {output_video_path}")
            except subprocess.CalledProcessError as e:
                print("❌ ffmpeg encoding failed:", e)

            if kwargs.get("remove_frames", True):
                print("🗑️ Removing temporary frame files...")
                for i in range(total_frames):
                    frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
                    if os.path.exists(frame_path):
                        os.remove(frame_path)
                print("✅ Temporary frames removed.")

    @timing
    def save_mp4_parallel(self, winMS=None, output_dir=None, **kwargs):
        from neuroencoders.importData.gui_elements import AnimatedPositionPlotter

        init_plotter: AnimatedPositionPlotter = self.init_plotter(
            winMS,
            output_dir=output_dir,
            setup_plot=True,
            init_animation=False,
            **kwargs,
        )
        phase = kwargs.get("phase", self.phase)

        save_path = os.path.join(
            init_plotter.output_dir,
            f"mouse_{self.mouse_name}_win_{winMS}_phase{phase}.mp4",
        )
        print(f"🎬 Saving video to {save_path} using parallel processing...")
        init_plotter.save_mp4_parallel(
            save_path=save_path,
            fps=kwargs.pop("fps", 40),
            dpi=kwargs.pop("dpi", 100),
            every_n_frames=kwargs.pop("every_n_frames", 1),
            n_workers=min(os.cpu_count() - 1, 24),
            **kwargs,
        )

    def retrain(self, window=None, which="both", **kwargs):
        """
        Retrain the model for the specified window size.

        Args:
            window (int or str): Window size in milliseconds. If None, retrains for all windows.
            which (str): Type of trainer to retrain ('ann', 'bayes', or 'both').

        kwargs: Additional keyword arguments for training such as:
            isPredLoss : bool, whether to predict loss.
            earlyStopping : bool, whether to use early stopping.
            scheduler : str, decay or fixed.

        Returns:
            None
        """

        if which.lower() in ["bayes", "both"]:
            self.bayes.train_order_by_pos(
                self.DataHelper.fullBehavior,
                l_function=self.l_function,
                **kwargs,
            )

        windows, winValues = self._select_window(window)
        for win, win_val in zip(windows, winValues):
            if which.lower() in ["ann", "both"]:
                self.ann.train(
                    self.data_helper.fullBehavior,
                    windowSizeMS=win_val,
                    l_function=self.l_function,
                    **kwargs,
                )

    def _select_window(self, window):
        """
        Helper function to select the appropriate window size based on the input.

        Args:
            window (int, str, or None): Window size to select. If None, selects all available windows. WARNING: Input must be in MS.

        Returns:
            list: List of window sizes as strings.
            list: List of window sizes as integers if available.
        """
        if window is None:
            windows = self.windows
            windows_values = self.windows_values
        elif isinstance(window, int):
            if window not in self.windows_values:
                raise ValueError(
                    f"Window size {window} not found in available windows: {self.windows_values}"
                )
            windows = [str(window)]
            windows_values = [window]
        elif isinstance(window, str):
            if window not in self.windows:
                raise ValueError(
                    f"Window size {window} not found in available windows: {self.windows}"
                )
            windows = [window]
            windows_values = [int(window)]
        else:
            raise TypeError(f"window must be an int or str, got {type(window)}")
        return windows, windows_values

    def get_epoch_interval(self, phase) -> Tuple[IntervalSet, np.ndarray]:
        phase_name = _normalize_phase_name(phase)
        return_dict = {
            "training": (
                getattr(self, "training", None),
                getattr(self, "trainMask", None),
            ),
            "testing": (
                getattr(self, "testing", None),
                getattr(self, "testMask", None),
            ),
            # pre is both Habituation and PreTests merged together
            "pre": (getattr(self, "pre", None), getattr(self, "preMask", None)),
            "pre_test": (getattr(self, "pre", None), getattr(self, "preMask", None)),
            "hab": (getattr(self, "hab", None), getattr(self, "habMask", None)),
            "cond": (getattr(self, "cond", None), getattr(self, "condMask", None)),
            "post": (getattr(self, "post", None), getattr(self, "postMask", None)),
            "post_test": (getattr(self, "post", None), getattr(self, "postMask", None)),
            "sleep": (getattr(self, "sleep", None), getattr(self, "sleepMask", None)),
            "presleep": (
                getattr(self, "presleep", None),
                getattr(self, "presleepMask", None),
            ),
            "postsleep": (
                getattr(self, "postsleep", None),
                getattr(self, "postsleepMask", None),
            ),
            "pre_sleep": (
                getattr(self, "presleep", None),
                getattr(self, "presleepMask", None),
            ),
            "post_sleep": (
                getattr(self, "postsleep", None),
                getattr(self, "postsleepMask", None),
            ),
        }
        if hasattr(self, "extinct") and hasattr(self, "extinctMask"):
            return_dict["extinction"] = (self.extinct, self.extinctMask)

        if phase_name not in return_dict:
            raise ValueError(
                f"Phase '{phase}' not recognized. Available phases: {list(return_dict.keys())}"
            )

        return return_dict[phase_name]

    def run_spike_alignment(self, **kwargs):
        """
        Run spike alignment for the mouse results.
        This method will align spikes based on the linearized positions and save the results.

        Args:
            **kwargs: Additional keyword arguments for spike alignment such as:
                force (bool): Whether to force re-alignment.
                useTrain (bool): Whether to use training data for alignment.
                useTest (bool): Whether to use testing data for alignment.
                sleepName (List[str]): List of sleep names to consider for alignment.
                phase (str): phase to use to compute the tuning curves and spike alignment.
        """
        from neuroencoders.importData.compareSpikeFiltering import WaveFormComparator

        force = kwargs.get("force", False)
        useTrain = kwargs.pop("useTrain", False)
        useTest = kwargs.pop("useTest", not useTrain)
        useAll = kwargs.pop("useAll", useTrain and useTest)
        if useAll:
            useTrain = True
            useTest = True
        redo = kwargs.pop("redo", False)
        phase = kwargs.pop("phase", self.phase)
        if phase != self.phase:
            warn(
                "Phase specified in kwargs is different from the current phase. This may lead to unexpected results."
            )
        fullBehavior = self.get_fullBehavior_from_phase(phase)
        positions = self.DataHelper.get_true_target(
            windowSizeMS=self.windows_values[-1],
            l_function=self.l_function,
            in_place=False,
        )
        fullBehavior["Positions"] = positions

        if not hasattr(self, "waveform_comparators") or force:
            if not hasattr(self, "bayes") or self.bayes is None:
                self.load_trainers(which="both", **kwargs)

            self.waveform_comparators: Dict[str, WaveFormComparator] = dict()
            for win, winValue in zip(self.windows, self.windows_values):
                self.waveform_comparators[win] = WaveFormComparator(
                    self.projects[win],
                    self.parameters[win],
                    fullBehavior,
                    winValue,
                    phase=phase,
                    useTrain=useTrain,
                    useTest=useTest,
                    useAll=useTrain and useTest,
                    **kwargs,
                )
                self.waveform_comparators[win].save_alignment_tools(
                    self.bayes, self.l_function, winValue, redo=redo
                )

    def get_fullBehavior_from_phase(
        self,
        phase: Literal[
            "training",
            "all",
            "pre",
            "preNoHab",
            "hab",
            "cond",
            "post",
            "postNoExtinction",
            "extinction",
        ],
    ):
        """
        Starting from base fullBehavior, simply return a fullBehavior with adapted train/test Epochs.
        """
        if phase == self.phase or phase == "training":
            return self.data_helper.fullBehavior

        if "_" in phase:
            phase = phase.strip("_")

        fullbehav_phase = get_behavior(self.data_helper.folder, phase=phase)

        return fullbehav_phase

    def convert_to_df(self, redo=False, disable=False):
        if (
            hasattr(self, "results_df")
            and not redo
            and (
                isinstance(self.results_df, pd.DataFrame)
                or isinstance(self.results_df, pd.DataFrame)
            )
        ):
            print("Results DataFrame already exists. Use redo=True to recreate it.")
            return self.results_df

        # Pre-check to avoid repeated hasattr calls
        has_resultsNN = hasattr(self, "resultsNN_phase")
        has_resultsNN_obj = hasattr(self, "resultsNN")
        has_bayes = hasattr(self, "resultsBayes") and "featurePred" in self.resultsBayes

        if not has_resultsNN:
            raise ValueError("resultsNN_phase not found in results")

        data = []
        total_iterations = len(self.suffixes) * len(self.windows_values)

        with tqdm(
            total=total_iterations,
            desc=f"Converting {self.mouse_name}",
            disable=disable,
        ) as pbar:
            for suffix in self.suffixes:
                # Pre-strip suffix once
                phase_name = suffix.strip("_") if suffix else "all"

                for id, win in enumerate(self.windows_values):
                    data_helper_win = self.data_helper
                    try:
                        resultsNN_suffix = self.resultsNN_phase[suffix]
                    except KeyError:
                        self.load_data(
                            suffixes=self.suffixes + [suffix],
                            redo=True,
                            add_full_pre="full_pre" in suffix,
                        )
                        resultsNN_suffix = self.resultsNN_phase[suffix]
                        self.suffixes.append(suffix)
                        self.suffixes = list(set(self.suffixes))
                    if (
                        resultsNN_suffix is None
                        or resultsNN_suffix["posIndex"][id] is None
                    ):
                        print(
                            f"Results for mouse {self.mouse_name} and suffix '{suffix}' not found in resultsNN_phase. Skipping this suffix."
                        )
                        pbar.update(1)
                        continue

                    # Extract posIndex once
                    posIndex = resultsNN_suffix["posIndex"][id].flatten()

                    # Get frequently used behavior data
                    fullBehavior = data_helper_win.fullBehavior
                    full_truePos_from_behavior = fullBehavior["Positions"]
                    speed = fullBehavior["Speed"].flatten()

                    # Compute linearized positions once
                    full_trueLinPos_from_behavior = self.l_function(
                        full_truePos_from_behavior[:, :2]
                    )[1]

                    # Compute direction once
                    direction_from_behavior = data_helper_win._get_traveling_direction(
                        full_trueLinPos_from_behavior
                    )[posIndex]

                    linTruePos = resultsNN_suffix["linearTrue"][id].flatten()
                    direction_fromNN = data_helper_win._get_traveling_direction(
                        linTruePos
                    )
                    if posIndex.max() == len(speed):
                        posIndex = posIndex - 1

                    # Build row dictionary
                    row = {
                        "nameExp": self.nameExp,
                        "mouse": self.mouse_name,
                        "manipe": self.manipe,
                        "phase": phase_name,
                        "winMS": win,
                        "asymmetry_index": data_helper_win.get_training_imbalance()
                        * np.ones_like(linTruePos),
                        "alignedTruePos_fromBehavior": full_truePos_from_behavior[
                            posIndex
                        ],
                        "alignedTrueLinPos_from_behavior": full_trueLinPos_from_behavior[
                            posIndex
                        ],
                        "alignedTimeBehavior": fullBehavior["positionTime"][posIndex],
                        "timeNN": resultsNN_suffix["times"][id].flatten(),
                        "alignedSpeed": speed[posIndex],
                        "posIndex_NN": posIndex,
                        "speedMask": resultsNN_suffix["speedMask"][id].flatten(),
                        "linearPred": resultsNN_suffix["linearPred"][id].flatten(),
                        "featurePred": resultsNN_suffix["featurePred"][id],
                        "featureTrue": resultsNN_suffix["featureTrue"][id],
                        "linearTrue": linTruePos,
                        "predLoss": resultsNN_suffix["predLoss"][id].flatten(),
                        "entropy": resultsNN_suffix["entropy"][id].flatten()
                        if "entropy" in resultsNN_suffix
                        else None,
                        "maxp": resultsNN_suffix["maxp"][id].flatten()
                        if "maxp" in resultsNN_suffix
                        else None,
                        "resultsNN": self.resultsNN if has_resultsNN_obj else None,
                        "direction_fromBehavior": direction_from_behavior,
                        "direction_fromNN": direction_fromNN,
                    }

                    # Add Bayesian results if available
                    # if has_bayes:
                    try:
                        try:
                            resultsBayes_suffix = self.resultsBayes_phase[suffix]
                        except KeyError:
                            self.load_bayes(
                                suffixes=self.suffixes + [suffix],
                                redo=True,
                                add_full_pre="full_pre" in suffix,
                            )
                            resultsBayes_suffix = self.resultsBayes_phase[suffix]
                        row["bayesPred"] = resultsBayes_suffix["featurePred"][id]
                        row["bayesLinPred"] = resultsBayes_suffix["linearPred"][
                            id
                        ].flatten()
                        row["bayesProba"] = resultsBayes_suffix["predLoss"][
                            id
                        ].flatten()
                        row["bayesTime"] = resultsBayes_suffix["times"][id].flatten()
                    except Exception as e:
                        print(
                            f"Warning: Failed to load Bayesian results for mouse {self.mouse_name}, suffix '{suffix}', window {win}. Error: {e}"
                        )

                    data.append(row)
                    pbar.update(1)

        try:
            self.results_df = pd.DataFrame(data)
            self.results_df.set_index(
                ["nameExp", "mouse", "manipe", "phase", "winMS"], inplace=True
            )
        except Exception as e:
            warn(f"Failed to create DataFrame: {e}. Returning None instead of df")
            self.results_data = data
            self.results_df = None
            return None
        return self.results_df

    def get_tuning_curves(
        self,
        suffix: Optional[str] = None,
        feature_name: str = "linearTrue",
        idWindow: int = 0,
        use_speed_filter: bool = True,
        count_thresh: Optional[int] = None,
        **kwargs,
    ):
        """
        Computes the tuning curves for all mice on one suffix.

        Parameters:
        - suffix: The suffix to use for accessing the results. If None, it will be determined as training.
        - feature_name: The name of the feature to compute tuning curves for (default is "linearTrue").
        - idWindow: The index of the window to use for accessing the feature and speed mask (default is 0).
        - use_speed_filter: Whether to apply a speed filter to the epochs used for computing tuning curves (default is True).
        - count_thresh: If provided, neurons with total counts below this threshold will be excluded from the tuning curves.
        - kwargs: Additional keyword arguments for plotting the tuning curves. If 'plot' is True (default), the tuning curves will be plotted. You can also provide 'sort_map' and 'list_neurons' for sorting the tuning curves.

        Returns:
        - final: A concatenated array of tuning curves for all mice.
        - sort_map: A mapping of neuron IDs to their sorted positions, if sorting was performed.
        """

        bin_size = kwargs.pop("bin_size", 0.036)
        mode = kwargs.pop("mode", "closest")

        final, id_neurons, spike_data, phase, extracted_fields = (
            _compute_tuning_curves_for_result(
                self,
                suffix=suffix,
                feature_name=feature_name,
                idWindow=idWindow,
                use_speed_filter=use_speed_filter,
                count_thresh=count_thresh,
                bin_size=bin_size,
                mode=mode,
                **kwargs,
            )
        )

        if kwargs.pop("plot", True):
            ordered, sort_map = self.compute_linear_tuning_curves_order(
                lin_place_fields=final.values,
                bin_edges=np.linspace(0, 1, final.values.shape[1] + 1),
                sort_map=kwargs.pop("sort_map", None),
                list_neurons=kwargs.pop("list_neurons", None),
            )
            title = kwargs.pop(
                "title",
                f"LT Curves on {feature_name} ({phase} - speed {use_speed_filter})",
            )
            kwargs["title"] = title
            self.plot_linear_tuning_curves(ordered, **kwargs)
            return final, sort_map, id_neurons

        return final, np.arange(final.shape[0]), id_neurons

    def plot_tuning_curves_in_order(self, d=2, n=5, **kwargs):
        if d == 1:
            return self.plot_linear_tuning_curves_in_order(n=n, **kwargs)
        elif d == 2:
            return self.plot_2d_tuning_curves_in_order(n=n, **kwargs)

    def plot_linear_tuning_curves_in_order(self, n=5, **kwargs):
        ax = kwargs.pop("ax", None)
        if ax is None:
            fig = plt.figure(figsize=(20, 8))
        else:
            fig = ax.figure

        final1d, id_neurons1d, _, _, extracted_fields = (
            _compute_tuning_curves_for_result(self, **kwargs)
        )
        bin_edges = np.linspace(0, 1, final1d.values.shape[1] + 1)
        ordered1d, sort_map = self.compute_linear_tuning_curves_order(
            lin_place_fields=final1d.values,
            bin_edges=bin_edges,
            sort_map=kwargs.get("sort_map", None),
            list_neurons=kwargs.get("list_neurons", None),
        )

        positions = Tsd(
            t=self.DataHelper.fullBehavior["positionTime"].flatten(),
            d=self.l_function(self.DataHelper.fullBehavior["Positions"][:, :2])[
                1
            ].flatten(),
        )

        time_epoch = self.get_epoch_interval(kwargs.get("suffix", "_training"))[0]
        not_nan_epoch = np.isnan(positions).threshold(0.5, "below").time_support
        ep = time_epoch.intersect(not_nan_epoch)

        if kwargs.get("use_speed_filter", True):
            speed_ep = self.DataHelper.get_mov_epochs()
            ep = ep.intersect(speed_ep)

        positions = positions.restrict(ep)
        linpos = np.linspace(0, 1, final1d.values.shape[1])

        for i in range(n):
            ax_top = fig.add_subplot(2, n, i + 1)
            tc_1d = ordered1d[i]
            tc_1d = (tc_1d - np.nanmin(tc_1d)) / (
                np.nanmax(tc_1d) - np.nanmin(tc_1d) + 1e-8
            )
            ax_top.plot(linpos, tc_1d)
            ax_top.set_xlabel("Linear Position")
            ax_top.set_ylabel("Firing Rate (normalized)")
            ax_top.set_title(f"Neu. {id_neurons1d[sort_map][i]} - Top {i + 1}")

            ax_bot = fig.add_subplot(2, n, n + i + 1)
            tc_1d = ordered1d[-(i + 1)]
            tc_1d = (tc_1d - np.nanmin(tc_1d)) / (
                np.nanmax(tc_1d) - np.nanmin(tc_1d) + 1e-8
            )
            ax_bot.plot(linpos, tc_1d)
            ax_bot.set_xlabel("Linear Position")
            ax_bot.set_ylabel("Firing Rate")
            ax_bot.set_title(
                f"Neu. {id_neurons1d[sort_map][-(i + 1)]} - Bottom {i + 1}"
            )

        plt.tight_layout()
        plt.show()

    def plot_2d_tuning_curves_in_order(self, n=5, **kwargs):
        ax = kwargs.pop("ax", None)
        if ax is None:
            fig = plt.figure(figsize=(20, 8))
        else:
            fig = ax.figure

        kwargs["feature_name"] = "linearTrue"
        title = kwargs.get("title", "2D Tuning Curves in Order")

        sigma = kwargs.pop("sigma", None)
        final1d, id_neurons1d, spike_data, _, extracted_fields = (
            _compute_tuning_curves_for_result(self, **kwargs)
        )
        bin_edges = np.linspace(0, 1, final1d.values.shape[1] + 1)
        _, sort_map_1d = self.compute_linear_tuning_curves_order(
            lin_place_fields=final1d.values,
            bin_edges=bin_edges,
            sort_map=kwargs.get("sort_map", None),
        )
        path = kwargs.get("path", None)

        kwargs["count_thresh"] = None
        kwargs["sigma"] = sigma
        kwargs["feature_name"] = "featureTrue"

        final2d, id_neurons2d, _, _, extracted_fields = (
            _compute_tuning_curves_for_result(self, n_dims=2, **kwargs)
        )
        bin_edges = np.linspace(0, 1, final2d.values.shape[1] + 1)

        ordered2d, _ = self.compute_linear_tuning_curves_order(
            lin_place_fields=final2d.values,
            bin_edges=bin_edges,
            sort_map=sort_map_1d,
        )

        allowed = self.get_allowed_mask_for_bin_size(
            ordered2d.shape[1], ordered2d.shape[2]
        ).T
        smoothed = np.empty_like(ordered2d)
        for i in range(ordered2d.shape[0]):
            smoothed[i] = topological_smooth(ordered2d[i], allowed, 1)
        ordered2d = smoothed

        positions = TsdFrame(
            t=self.DataHelper.fullBehavior["positionTime"].flatten(),
            d=self.DataHelper.fullBehavior["Positions"][:, :2],
        )

        time_epoch = self.get_epoch_interval(kwargs.get("suffix", "_training"))[0]
        not_nan_epoch = np.isnan(positions).any(1).threshold(0.5, "below").time_support
        ep = time_epoch.intersect(not_nan_epoch)

        if kwargs.get("use_speed_filter", True):
            speed_ep = self.DataHelper.get_mov_epochs()
            ep = ep.intersect(speed_ep)

        positions = positions.restrict(ep)
        extent = (0, 1, 0, 1)

        real_neuron_ids = list(spike_data.keys())
        max_neurons = min(n, len(real_neuron_ids))
        real_max = np.ceil(max_neurons / 2).astype(int)
        for i in range(real_max):
            # --- TOP ROW ---
            ax_top = fig.add_subplot(2, real_max, i + 1)
            tc_2d = ordered2d[i].T
            tc_2d = (tc_2d - np.nanmin(tc_2d)) / (
                np.nanmax(tc_2d) - np.nanmin(tc_2d) + 1e-8
            )
            ax_top.imshow(tc_2d, aspect="auto", origin="lower", extent=extent, zorder=1)

            # # Map positional index to actual dictionary key
            # pos_idx_top = id_neurons1d[sort_map_1d][i]
            # real_id_top = real_neuron_ids[pos_idx_top]

            real_id_top = id_neurons1d[sort_map_1d][i]

            spike_pos = spike_data[real_id_top].restrict(ep).value_from(positions)
            ax_top.scatter(
                spike_pos[:, 0],
                spike_pos[:, 1],
                s=2,
                alpha=0.2,
                marker="+",
                c="red",
                zorder=2,
            )
            try:
                basic_neuron_info = self.DataHelper.basicNeuronInfo
                field = np.array(
                    basic_neuron_info["PlaceCells"]
                    .get("stats")[real_id_top]
                    .get("field")
                ).astype(float)

                if real_id_top in extracted_fields:
                    field = extracted_fields[real_id_top]
                    print(f"Using extracted field for neuron {real_id_top}")
                else:
                    print(
                        f"No extracted field for neuron {real_id_top}, using basic neuron info"
                    )
                    print(extracted_fields.keys())

                if field is not None:
                    if len(field.shape) == 2:
                        # Copy and convert to float to safely assign np.nan
                        f = field.astype(float).copy()
                        if (
                            np.nanmax(f) == np.nanmin(f)
                            or np.all(f == 1)
                            or np.all(f == 0)
                        ):
                            f = np.full_like(
                                f, np.nan
                            )  # Set all values to NaN if uniform
                        f[f <= 0] = np.nan
                        ax_top.imshow(
                            f,
                            aspect="auto",
                            origin="lower",
                            extent=extent,
                            alpha=0.4,
                            zorder=1.5,
                        )
                    else:
                        for f_orig in field:
                            f = f_orig.astype(float).copy()
                            if (
                                np.nanmax(f) == np.nanmin(f)
                                or np.all(f == 1)
                                or np.all(f == 0)
                            ):
                                f = np.full_like(
                                    f, np.nan
                                )  # Set all values to NaN if uniform
                            f[f <= 0] = np.nan
                            ax_top.imshow(
                                f,
                                aspect="auto",
                                origin="lower",
                                extent=extent,
                                alpha=0.4,
                                zorder=1.5,
                            )
            except Exception as e:
                warn(f"Failed to retrieve basic neuron info for Top {i + 1}: {e}")
            ax_top.set_xlabel("X")
            ax_top.set_ylabel("Y")
            ax_top.set_title(f"Neu. {real_id_top} - Top {i + 1}")

            # --- BOTTOM ROW ---
            ax_bot = fig.add_subplot(2, real_max, 2 * real_max - i)
            tc_2d = ordered2d[-(i + 1)].T
            tc_2d = (tc_2d - np.nanmin(tc_2d)) / (
                np.nanmax(tc_2d) - np.nanmin(tc_2d) + 1e-8
            )
            ax_bot.imshow(tc_2d, aspect="auto", origin="lower", extent=extent, zorder=1)

            # Map positional index to actual dictionary key
            # pos_idx_bot = id_neurons1d[sort_map_1d][-(i + 1)]
            # real_id_bot = real_neuron_ids[pos_idx_bot]

            real_id_bot = id_neurons1d[sort_map_1d][-(i + 1)]

            spike_pos = spike_data[real_id_bot].restrict(ep).value_from(positions)
            ax_bot.scatter(
                spike_pos[:, 0],
                spike_pos[:, 1],
                s=2,
                alpha=0.2,
                marker="+",
                c="red",
                zorder=2,
            )

            try:
                basic_neuron_info = self.DataHelper.basicNeuronInfo
                field = np.array(
                    basic_neuron_info["PlaceCells"]
                    .get("stats")[real_id_bot]
                    .get("field")
                ).astype(float)

                field = extracted_fields.get(
                    int(real_id_bot), field
                )  # Use extracted field if available

                if field is not None:
                    if len(field.shape) == 2:
                        f = field.astype(float).copy()
                        if (
                            np.nanmax(f) == np.nanmin(f)
                            or np.all(f == 1)
                            or np.all(f == 0)
                        ):
                            f = np.full_like(
                                f, np.nan
                            )  # Set all values to NaN if uniform
                        f[f <= 0] = np.nan
                        ax_bot.imshow(
                            f,
                            aspect="auto",
                            origin="lower",
                            extent=extent,
                            alpha=0.4,
                            zorder=1.5,
                        )
                    else:
                        for f_orig in field:
                            f = f_orig.astype(float).copy()
                            if (
                                np.nanmax(f) == np.nanmin(f)
                                or np.all(f == 1)
                                or np.all(f == 0)
                            ):
                                f = np.full_like(f, np.nan)
                            f[f <= 0] = np.nan
                            ax_bot.imshow(
                                f,
                                aspect="auto",
                                origin="lower",
                                extent=extent,
                                alpha=0.4,
                                zorder=1.5,
                            )
            except Exception as e:
                warn(f"Failed to retrieve basic neuron info for Bottom {i + 1}: {e}")
            ax_bot.set_xlabel("X")
            ax_bot.set_ylabel("Y")
            ax_bot.set_title(f"Neu. {real_id_bot} - Bottom {i + 1}")

        if title is not None:
            plt.suptitle(title, fontsize=16)

        plt.tight_layout()

        if path is not None:
            plt.savefig(path)

        if ax is None:
            plt.show()

    def plot_respi_spectro_during_immobility(
        self, which: str = "freezing", path: Optional[str] = None, **kwargs
    ):
        try:
            respi = self.DataHelper.get_respi_data(network_path=self.network_path)
        except FileNotFoundError:
            respi = self.DataHelper.get_respi_data(self.network_path)

        max_respi_freq = kwargs.get("max_respi_freq", None)
        smooth_fact = kwargs.get("smooth_fact", 5)
        bin_size = kwargs.get("bin_size", 1)
        phase = kwargs.get("phase", "cond")
        interval_set = getattr(self, phase)

        if which == "freezing":
            interval = self.DataHelper.get_freeze_epochs()
        elif which == "ripples":
            interval = self.DataHelper.get_ripples_epochs(before=0.07, after=0.07)
        elif which == "stims":
            interval = self.DataHelper.get_stim_epochs()
        else:
            raise ValueError(
                "Invalid 'which' parameter. Choose from 'freezing', 'ripples', or 'stims'."
            )

        spectr, _ = self.DataHelper.compute_breathing_rate(
            spectro_tsd=respi, bin_size=bin_size, smooth_fact=smooth_fact
        )

        if max_respi_freq is not None:
            respi = respi.loc[[i for i in respi.columns if i <= max_respi_freq]]

        to_plot = respi.restrict(interval)

        to_plot_clean = to_plot.restrict(interval_set)

        results = self.resultsNN_phase[f"_{phase}"]

        pred_pos = results["linearPred"][0]
        true_pos = results["linearTrue"][0]
        times = results["times"][0]

        spectr = spectr.restrict(self.DataHelper.freeze_epochs).restrict(interval_set)
        pred_tsd = (
            Tsd(t=times, d=pred_pos)
            .restrict(interval_set)
            .restrict(self.DataHelper.freeze_epochs)
        )
        true_tsd = (
            Tsd(t=times, d=true_pos)
            .restrict(interval_set)
            .restrict(self.DataHelper.freeze_epochs)
        )
        stim_tsd = (
            self.DataHelper.get_stim_epochs()
            .intersect(interval_set)
            .intersect(self.DataHelper.freeze_epochs)
        )
        ripples_ts = (
            Ts(self.tRipples)
            .restrict(interval_set)
            .restrict(self.DataHelper.freeze_epochs)
        )

        # -------------------------------------------------------------------------
        # NEW: Create a continuous virtual time index to defeat non-linear spacing
        # -------------------------------------------------------------------------
        timestamps = to_plot_clean.as_units("s").index.values
        n_samples = len(timestamps)
        virtual_time = np.arange(n_samples)  # Simply 0, 1, 2, ..., N

        # Extent for imshow now uses indices instead of raw absolute time
        extent = [0, n_samples - 1, to_plot_clean.columns[0], to_plot_clean.columns[-1]]

        # Helper function to map non-linear timestamps to continuous virtual indices
        def time_to_index(t_array, reference_timestamps=timestamps):
            # Searches where the raw timestamps fit into our sliced/concatenated array
            return np.searchsorted(reference_timestamps, t_array)

        # 2. Map zones to their designated colors
        zone_color_dict = ZONE_COLORS

        # 3. Create a 3-panel stacked layout
        fig, (ax_hypno, ax_matrix, ax_bias) = plt.subplots(
            nrows=3,
            ncols=1,
            figsize=(14, 11),
            sharex=True,  # This still works flawlessly using indices!
            gridspec_kw={"height_ratios": [1, 3, 1.5]},
        )

        # -------------------------------------------------------------------------
        # PANEL 1: Hypnogram (Zone Epochs mapped to index space)
        # -------------------------------------------------------------------------
        zone_labels = self.DataHelper.ZoneLabels
        self.DataHelper._compute_zone_epochs()
        y_ticks = np.arange(len(zone_labels))

        zone_mapping = {
            "Safe": 1,
            "SafeCenter": 2,
            "SafeFar": 3,
            "Center": 4,
            "ShockFar": 5,
            "ShockCenter": 5,
            "Shock": 6,
        }
        zone_labels = sorted(zone_labels, key=lambda t: zone_mapping[t])

        for y_idx, zone_name in enumerate(zone_labels):
            zone_epochs = getattr(self.DataHelper, f"{zone_name}_EpochAligned")
            zone_epochs_clean = zone_epochs.intersect(
                to_plot_clean.time_support
            )  # Match the exact matrix timeframe

            for start, end in zip(zone_epochs_clean.start, zone_epochs_clean.end):
                # Convert absolute epochs boundaries into their corresponding indexed positions
                start_idx = time_to_index(start)
                end_idx = time_to_index(end)

                ax_hypno.hlines(
                    y=y_idx,
                    xmin=start_idx,
                    xmax=end_idx,
                    color=zone_color_dict[zone_name],
                    linewidth=6,
                )

        ax_hypno.set_yticks(y_ticks)
        ax_hypno.set_yticklabels(zone_labels)
        ax_hypno.set_ylim(-0.5, len(zone_labels) - 0.5)
        ax_hypno.invert_yaxis()
        ax_hypno.set_ylabel("Zones")
        ax_hypno.grid(axis="x", alpha=0.3, linestyle="--")
        ax_hypno.title.set_text(
            "Behavioral Zone, OB spectro and linear predictions (Concatenated Freeze Epochs)"
        )

        # -------------------------------------------------------------------------
        # PANEL 2: Main Continuous Matrix
        # -------------------------------------------------------------------------
        ax_matrix.imshow(
            to_plot_clean.values.T,
            aspect="auto",
            extent=extent,
            cmap="cmc.batlow",
            origin="lower",
        )
        ax_matrix.plot(
            virtual_time,
            to_plot_clean.value_from(spectr).values,
            color="grey",
            label="Detected breathing rate",
            linewidth=1.5,
        )
        ax_matrix.set_ylabel("Frequency (Hz)")

        # -------------------------------------------------------------------------
        # PANEL 3: Evolution of Shock Zone Bias (Decoded vs True)
        # -------------------------------------------------------------------------
        true_tsd = to_plot_clean.value_from(
            true_tsd.restrict(to_plot_clean.time_support)
        )
        pred_tsd = to_plot_clean.value_from(
            pred_tsd.restrict(to_plot_clean.time_support)
        )

        try:
            # Smooth in value space so non-linear gaps don't corrupt the smoothing logic
            true_vals = true_tsd.smooth(3).values
            pred_vals = pred_tsd.smooth(3).values
        except ValueError:
            true_vals = true_tsd.values
            pred_vals = pred_tsd.values

        # We plot directly against our linear virtual_time step spacing
        ax_bias.plot(
            virtual_time,
            true_vals,
            color="crimson",
            alpha=0.8,
            label="True Position",
            linewidth=1.5,
        )
        ax_bias.plot(
            virtual_time,
            pred_vals,
            color="navy",
            alpha=0.8,
            label="Predicted Position",
            linewidth=1.5,
        )

        ax_bias.set_ylabel("Shock Zone Bias\n(1=Safe, 0=Shock)")
        ax_bias.set_xlabel("Cumulative Sliced Time (Samples)")
        ax_bias.grid(True, alpha=0.3, linestyle="--")
        ax_bias.set_xlim(0, n_samples - 1)

        tick_locs = ax_bias.get_xticks()
        ax_bias.set_xticklabels([f"{int(loc)}" for loc in tick_locs])

        for end_time in stim_tsd.intersect(to_plot_clean.time_support).end:
            stim_idx = time_to_index(end_time)
            ax_matrix.axvline(stim_idx, linestyle="--", c=ALL_STIMS_COLOR, label="Stim")
            ax_bias.plot(stim_idx, 1.1, "*", c=ALL_STIMS_COLOR, label="Stim")

        for end_time in ripples_ts.restrict(to_plot_clean.time_support).times():
            ripples_idx = time_to_index(end_time)
            ax_matrix.plot(
                ripples_idx,
                max(to_plot_clean.columns.values) - 1,
                "*",
                c=RIPPLES_COLOR,
                zorder=4,
                label="Ripple",
            )
            ax_bias.plot(ripples_idx, 1.1, "*", c=RIPPLES_COLOR, label="Ripple")

        handles, labels = ax_bias.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        handles_mat, labels_mat = ax_matrix.get_legend_handles_labels()
        by_label.update(dict(zip(labels_mat, handles_mat)))
        plt.legend(by_label.values(), by_label.keys(), loc="best")
        plt.tight_layout()

        if path is not None:
            import pathlib

            if not pathlib.Path(path).suffix:
                plt.savefig(
                    os.path.join(path, f"OB_spectro_during_{which}.png"), dpi=300
                )
                plt.savefig(os.path.join(path, f"OB_spectro_during_{which}.svg"))
            else:
                suffix = pathlib.Path(path).suffix
                # If the provided path has an extension, save directly to that path + svg
                plt.savefig(path, dpi=300)
                if suffix != ".svg":
                    plt.savefig(path.replace(suffix, ".svg"))

        plt.show()

    def compute_freeze_onoff_counts(
        self, wi=2.0, bin_size=0.05, smooth_sigma=0.05, count_thresh=200
    ) -> Optional[Dict[str, Any]]:
        """
        Identifies ON, OFF, Uninfluenced, and NAN (below threshold) freezing neurons
        using raw count/firing rates.
        """
        print("Computing freeze ON/OFF counts...")
        try:
            spikes = self.DataHelper.get_spike_data()
        except FileNotFoundError:
            if os.path.isfile(os.path.join(self.network_path, "SpikeData.mat")):
                import shutil

                shutil.copyfile(
                    os.path.join(self.network_path, "SpikeData.mat"),
                    os.path.join(self.DataHelper.folder, "SpikeData.mat"),
                )
                spikes = self.DataHelper.get_spike_data()
            else:
                raise

        cond_epoch = IntervalSet(self.cond)
        freeze_epochs = self.DataHelper.get_freeze_epochs().intersect(cond_epoch)
        if len(freeze_epochs) == 0:
            return None

        # Get raw spike counts per bin restricted to the target condition epoch
        spikes_cond = spikes.restrict(cond_epoch)
        counts = spikes_cond.count(bin_size)

        # Calculate the total integrated spike count for each neuron across the entire epoch
        total_counts_per_neuron = np.array(counts.restrict(freeze_epochs).sum(axis=0))

        # 1. IDENTIFY NAN NEURONS (Below count threshold)
        valid_mask = total_counts_per_neuron >= count_thresh
        nan_neurons_mask = ~valid_mask
        n_neurons_raw = len(valid_mask)

        print(
            f"{valid_mask.sum()} neurons passed the {count_thresh} thresh out of {n_neurons_raw}"
        )

        if valid_mask.sum() == 0:
            return None

        # Convert counts to firing rates (Hz) and smooth for robust PETH calculations
        fr = counts / bin_size
        smoothed_fr = fr.smooth(smooth_sigma)

        onsets = Ts(freeze_epochs.start)
        offsets = Ts(freeze_epochs.end)

        peth_on = compute_perievent(
            smoothed_fr, onsets, window=(-wi, wi), epochs=cond_epoch
        )
        peth_off = compute_perievent(
            smoothed_fr, offsets, window=(-wi, wi), epochs=cond_epoch
        )

        # Extract trial-averaged timecourses
        mean_on = np.nanmean(peth_on.values, axis=1).astype(float)
        mean_off = np.nanmean(peth_off.values, axis=1).astype(float)

        mean_on[np.isinf(mean_on)] = np.nan
        mean_off[np.isinf(mean_off)] = np.nan

        t_on = peth_on.times()
        t_off = peth_off.times()

        # Define baseline vs active freezing windows
        baseline_mask = t_on <= -0.5
        response_mask_on = (t_on >= 0.0) & (t_on <= wi)
        response_mask_off = t_off <= 0
        response_mask = np.concatenate([response_mask_on, response_mask_off])
        mean_full = np.vstack([mean_on, mean_off])

        # Compute raw average firing rates within windows
        base_line_avg = np.nanmean(mean_on[baseline_mask, :], axis=0)
        response_avg = np.nanmean(mean_full[response_mask, :], axis=0)

        # Absolute difference in firing rate (Hz)
        modulation = response_avg - base_line_avg

        # 2. CLASSIFY ON & OFF NEURONS (Must be valid)
        on_neurons_mask = (modulation > 0.5) & valid_mask
        off_neurons_mask = (modulation < -1) & valid_mask

        # 3. IDENTIFY UNINFLUENCED NEURONS
        # (Valid, but modulation doesn't cross either threshold boundary)
        uninfluenced_neurons_mask = (
            valid_mask & (~on_neurons_mask) & (~off_neurons_mask)
        )

        # 4. EXTRACT INTEGER EXPERIMENTAL IDs/INDICES
        all_indices = np.array(list(spikes_cond.keys()))

        on_ids = all_indices[on_neurons_mask]
        off_ids = all_indices[off_neurons_mask]
        uninfluenced_ids = all_indices[uninfluenced_neurons_mask]
        nan_ids = all_indices[nan_neurons_mask]

        # Sort map layout calculation based on mean activation trajectory
        sort_idx = np.argsort(np.nanmean(mean_on, axis=0))

        return {
            "peth_on": peth_on,
            "peth_off": peth_off,
            "mean_on_raw": mean_on,
            "mean_off_raw": mean_off,
            "sort_idx": sort_idx,
            "n_neurons_raw": n_neurons_raw,
            "valid_mask": valid_mask,
            # Boolean logical masks (same length as the original spike object)
            "on_neurons_mask": on_neurons_mask,
            "off_neurons_mask": off_neurons_mask,
            "uninfluenced_neurons_mask": uninfluenced_neurons_mask,
            "nan_neurons_mask": nan_neurons_mask,
            "neuron_ids": all_indices,
            # Integer indices of specific subpopulations
            "on_ids": on_ids,
            "off_ids": off_ids,
            "uninfluenced_ids": uninfluenced_ids,
            "nan_ids": nan_ids,
        }

    def plot_concatenated_freeze_dynamics(
        self, peth_results: Optional[Dict[str, Any]] = None, **kwargs
    ):
        """
        Concatenates peth_on and peth_off to create a continuous 6-second PETH:
        [-2 to 0] relative to onset
        [0 to 2] relative to onset (representing the freeze duration)
        [0 to 2] relative to offset
        """
        if peth_results is None:
            peth_results = self.compute_freeze_onoff_counts(**kwargs)
        # 1. Reconstruct time axes (assuming -2.0 to 2.0s based on the shape 81)
        n_bins = peth_results["mean_on_raw"].shape[0]
        t_on = np.linspace(-2.0, 2.0, n_bins)
        t_off = np.linspace(-2.0, 2.0, n_bins)

        # 2. Slice the arrays according to the requested windows
        mask_pre = t_on <= 0  # -2 to 0 onset
        mask_during = t_on > 0  # 0 to 2 onset
        mask_post = t_off > 0  # 0 to 2 offset

        part1 = peth_results["mean_on_raw"][mask_pre, :]
        part2 = peth_results["mean_on_raw"][mask_during, :]
        part3 = peth_results["mean_off_raw"][mask_post, :]

        # Concatenate in time (axis 0)
        concat_raw = np.vstack([part1, part2, part3])

        # Build the continuous time axis for plotting
        t1 = t_on[mask_pre]
        t2 = t_on[mask_during]
        t3 = t_off[mask_post] + 2.0  # Shift offset time by +2s to make it continuous
        time_concat = np.concatenate([t1, t2, t3])

        # 3. Isolate ON and OFF populations
        on_traces = concat_raw[:, peth_results["on_neurons_mask"]]
        off_traces = concat_raw[:, peth_results["off_neurons_mask"]]

        # Calculate population averages & standard errors
        on_mean = np.nanmean(on_traces, axis=1)
        on_err = np.nanstd(on_traces, axis=1) / np.sqrt(max(1, on_traces.shape[1]))

        off_mean = np.nanmean(off_traces, axis=1)
        off_err = np.nanstd(off_traces, axis=1) / np.sqrt(max(1, off_traces.shape[1]))

        # 4. Setup Figure
        fig, axs = plt.subplots(
            1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1.2]}
        )

        # --- Panel A: Population Average Traces ---
        axs[0].plot(
            time_concat,
            on_mean,
            color="crimson",
            lw=2,
            label=f"ON Neurons (n={len(peth_results['on_ids'])})",
        )
        axs[0].fill_between(
            time_concat, on_mean - on_err, on_mean + on_err, color="crimson", alpha=0.2
        )

        axs[0].plot(
            time_concat,
            off_mean,
            color="royalblue",
            lw=2,
            label=f"OFF Neurons (n={len(peth_results['off_ids'])})",
        )
        axs[0].fill_between(
            time_concat,
            off_mean - off_err,
            off_mean + off_err,
            color="royalblue",
            alpha=0.2,
        )

        # Add visual markers for Onset and Offset
        axs[0].axvline(0, color="black", linestyle="--", lw=1.5, label="Onset")
        axs[0].axvline(2, color="black", linestyle=":", lw=1.5, label="Offset")
        axs[0].axvspan(0, 2, color="gray", alpha=0.1)

        axs[0].set_title("Concatenated PETH (Onset -> Offset)", fontweight="bold")
        axs[0].set_xlabel("Time (s) [0=Onset, 2=Offset]")
        axs[0].set_ylabel("Firing Rate (Hz)")
        axs[0].legend(frameon=False)
        axs[0].spines[["top", "right"]].set_visible(False)

        # --- Panel B: Z-Scored Heatmap of All Valid Neurons ---
        valid_sort_idx = [
            i for i in peth_results["sort_idx"] if peth_results["valid_mask"][i]
        ]
        sorted_valid_traces = concat_raw[:, valid_sort_idx].T

        # Z-score each neuron's trace independently
        z_traces = (
            sorted_valid_traces - np.mean(sorted_valid_traces, axis=1, keepdims=True)
        ) / (np.std(sorted_valid_traces, axis=1, keepdims=True) + 1e-9)

        im = axs[1].imshow(
            z_traces,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            extent=[time_concat[0], time_concat[-1], 0, len(valid_sort_idx)],
        )

        axs[1].axvline(0, color="white", linestyle="--", lw=1.5)
        axs[1].axvline(2, color="white", linestyle=":", lw=1.5)

        axs[1].set_title(
            f"Z-Scored Firing Rates (Valid n={len(valid_sort_idx)})", fontweight="bold"
        )
        axs[1].set_xlabel("Time (s) [0=Onset, 2=Offset]")
        axs[1].set_ylabel("Neurons (Sorted by activation)")

        cbar = plt.colorbar(im, ax=axs[1], pad=0.02)
        cbar.set_label("Z-score", rotation=270, labelpad=15)

        plt.tight_layout()
        plt.show()

    def compute_event_onoff_counts(
        self,
        wi=2.0,
        bin_size=0.05,
        smooth_sigma=0.05,
        count_thresh=200,
        around="ripples",
        focus_on=0.5,
    ) -> Optional[Dict[str, Any]]:
        """
        Identifies ON, OFF, Neutral, and NAN modulated neurons around single-point events
        (ripples/stims). If around="stims", extracts a 5th 'Delayed ON' population.
        """
        try:
            spikes = self.DataHelper.get_spike_data()
        except FileNotFoundError:
            if os.path.isfile(os.path.join(self.network_path, "SpikeData.mat")):
                import shutil

                shutil.copyfile(
                    os.path.join(self.network_path, "SpikeData.mat"),
                    os.path.join(self.DataHelper.folder, "SpikeData.mat"),
                )
                spikes = self.DataHelper.get_spike_data()
            else:
                raise

        cond_epoch = IntervalSet(self.cond)

        # --- SINGLE POINT EVENT EXTRACTION ---
        if around == "ripples":
            event_ts = Ts(self.tRipples).restrict(cond_epoch)
        elif around == "stims":
            event_ts = Ts(self.DataHelper.get_stim_epochs().start).restrict(cond_epoch)
        else:
            raise ValueError(
                f"Undefined value {around}: choose between either 'ripples' or 'stims'"
            )

        if len(event_ts) == 0:
            return None

        # Calculate raw spike counts per bin over the condition epoch
        spikes_cond = spikes.restrict(cond_epoch)
        counts = spikes_cond.count(bin_size)

        # 1. IDENTIFY NAN NEURONS (Below count threshold)
        total_counts_per_neuron = np.array(counts.sum(axis=0))
        valid_mask = total_counts_per_neuron >= count_thresh
        nan_neurons_mask = ~valid_mask
        n_neurons_raw = len(valid_mask)

        print(
            f"{valid_mask.sum()} neurons passed the {count_thresh} thresh out of {n_neurons_raw}"
        )

        if valid_mask.sum() == 0:
            return None

        # Convert counts to firing rates (Hz) and apply smoothing
        fr = counts / bin_size
        smoothed_fr = fr.smooth(smooth_sigma)

        # --- SINGLE PETH COMPUTATION ---
        peth_event = compute_perievent(
            smoothed_fr, event_ts, window=(-wi, wi), epochs=cond_epoch
        )

        # Extract trial-averaged timecourse along axis=1 -> Shape: [time_bins, neurons]
        mean_event = np.nanmean(peth_event.values, axis=1).astype(float)
        mean_event[np.isinf(mean_event)] = np.nan

        t_event = peth_event.times()

        # Define baseline window
        baseline_mask = t_event <= -0.1
        base_line_avg = np.nanmean(mean_event[baseline_mask, :], axis=0)

        # Initialize empty placeholder masks for conditional delayed logic
        delayed_on_neurons_mask = np.zeros(n_neurons_raw, dtype=bool)

        # =========================================================
        # TARGET POPULATION CLASSIFICATION
        # =========================================================
        if around == "stims":
            # Window A: Immediate response window (0 to 250ms)
            early_mask = (t_event >= 0.0) & (t_event <= 0.25)
            early_avg = np.nanmean(mean_event[early_mask, :], axis=0)
            early_mod = early_avg - base_line_avg

            # Window B: Delayed response window (250ms to focus_on)
            # Safe boundary catch: if focus_on is <= 250ms, fallback to look up to wi (2.0s)
            late_end = focus_on if focus_on > 0.25 else wi
            late_mask = (t_event > 0.25) & (t_event <= late_end)
            late_avg = np.nanmean(mean_event[late_mask, :], axis=0)
            late_mod = late_avg - base_line_avg

            # Define immediate early responses
            on_neurons_mask = (early_mod > 1.0) & valid_mask
            off_neurons_mask = (early_mod < -1.0) & valid_mask

            # Define delayed on: neutral early, but active late
            was_early_neutral = (early_mod <= 1.0) & (early_mod >= -1.0)
            delayed_on_neurons_mask = was_early_neutral & (late_mod > 1.0) & valid_mask

        else:
            # Standard Ripples Logic: Single unified focus_on window
            response_mask = (t_event >= 0.0) & (t_event <= focus_on)
            response_avg = np.nanmean(mean_event[response_mask, :], axis=0)
            modulation = response_avg - base_line_avg

            on_neurons_mask = (modulation > 1.0) & valid_mask
            off_neurons_mask = (modulation < -1.0) & valid_mask

        # Identify Uninfluenced/Neutral Neurons (Valid, but missed all active criteria)
        uninfluenced_neurons_mask = (
            valid_mask
            & (~on_neurons_mask)
            & (~off_neurons_mask)
            & (~delayed_on_neurons_mask)
        )

        all_indices = np.array(list(spikes_cond.keys()))

        on_ids = all_indices[on_neurons_mask]
        off_ids = all_indices[off_neurons_mask]
        delayed_on_ids = all_indices[delayed_on_neurons_mask]
        uninfluenced_ids = all_indices[uninfluenced_neurons_mask]
        nan_ids = all_indices[nan_neurons_mask]

        # Sort map layout calculation based on mean activation trajectory
        sort_idx = np.argsort(np.nanmean(mean_event, axis=0))

        return {
            "peth_event": peth_event,
            "mean_event_raw": mean_event,
            "sort_idx": sort_idx,
            "n_neurons_raw": n_neurons_raw,
            "valid_mask": valid_mask,
            # Boolean logical masks (Full length of neuron arrays)
            "on_neurons_mask": on_neurons_mask,
            "off_neurons_mask": off_neurons_mask,
            "delayed_on_neurons_mask": delayed_on_neurons_mask,
            "uninfluenced_neurons_mask": uninfluenced_neurons_mask,
            "nan_neurons_mask": nan_neurons_mask,
            # Integer experimental identity IDs
            "on_ids": on_ids,
            "off_ids": off_ids,
            "delayed_on_ids": delayed_on_ids,
            "uninfluenced_ids": uninfluenced_ids,
            "nan_ids": nan_ids,
        }

    def plot_event_onoff_dynamics(
        self, peth_results: Optional[Dict[str, Any]] = None, **kwargs
    ):
        """
        Takes the dictionary output from compute_event_onoff_counts
        and generates a 2-panel population summary.
        """
        if peth_results is None:
            peth_results = self.compute_event_onoff_counts(**kwargs)

        event_name = kwargs.get(
            "around", kwargs.get("event_name", "ripples")
        ).capitalize()

        # 1. Reconstruct the time axis
        mean_event = peth_results["mean_event_raw"]
        time_axis = peth_results["peth_event"].times()

        # 2. Isolate ON, OFF, and Delayed populations
        on_traces = mean_event[:, peth_results["on_neurons_mask"]]
        off_traces = mean_event[:, peth_results["off_neurons_mask"]]
        delayed_traces = mean_event[:, peth_results["delayed_on_neurons_mask"]]

        # Calculate population averages & standard errors (ignoring NaNs)
        on_mean = (
            np.nanmean(on_traces, axis=1)
            if on_traces.shape[1] > 0
            else np.zeros_like(time_axis)
        )
        on_err = np.nanstd(on_traces, axis=1) / np.sqrt(max(1, on_traces.shape[1]))

        off_mean = (
            np.nanmean(off_traces, axis=1)
            if off_traces.shape[1] > 0
            else np.zeros_like(time_axis)
        )
        off_err = np.nanstd(off_traces, axis=1) / np.sqrt(max(1, off_traces.shape[1]))

        delayed_mean = (
            np.nanmean(delayed_traces, axis=1)
            if delayed_traces.shape[1] > 0
            else np.zeros_like(time_axis)
        )
        delayed_err = np.nanstd(delayed_traces, axis=1) / np.sqrt(
            max(1, delayed_traces.shape[1])
        )

        # 3. Setup Figure
        fig, axs = plt.subplots(
            1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1.2]}
        )

        # --- Panel A: Population Average Traces ---
        axs[0].plot(
            time_axis,
            on_mean,
            color="crimson",
            lw=2,
            label=f"ON Neurons (n={len(peth_results['on_ids'])})",
        )
        axs[0].fill_between(
            time_axis, on_mean - on_err, on_mean + on_err, color="crimson", alpha=0.2
        )

        axs[0].plot(
            time_axis,
            off_mean,
            color="royalblue",
            lw=2,
            label=f"OFF Neurons (n={len(peth_results['off_ids'])})",
        )
        axs[0].fill_between(
            time_axis,
            off_mean - off_err,
            off_mean + off_err,
            color="royalblue",
            alpha=0.2,
        )

        if len(peth_results["delayed_on_ids"]) > 0:
            axs[0].plot(
                time_axis,
                delayed_mean,
                color="darkorange",
                lw=2,
                linestyle="--",
                label=f"Delayed ON (n={len(peth_results['delayed_on_ids'])})",
            )
            axs[0].fill_between(
                time_axis,
                delayed_mean - delayed_err,
                delayed_mean + delayed_err,
                color="darkorange",
                alpha=0.2,
            )

        axs[0].axvline(
            0,
            color="black",
            linestyle="--",
            lw=1.5,
            alpha=0.8,
            label=f"{event_name} Onset",
        )

        axs[0].set_title(f"Population Average around {event_name}", fontweight="bold")
        axs[0].set_xlabel(f"Time from {event_name} (s)")
        axs[0].set_ylabel("Firing Rate (Hz)")
        axs[0].legend(frameon=False)
        axs[0].spines[["top", "right"]].set_visible(False)

        # --- Panel B: Z-Scored Heatmap of All Valid Neurons ---
        valid_sort_idx = [
            i for i in peth_results["sort_idx"] if peth_results["valid_mask"][i]
        ]
        sorted_valid_traces = mean_event[:, valid_sort_idx].T

        # Z-score each neuron's trace independently
        z_traces = (
            sorted_valid_traces - np.mean(sorted_valid_traces, axis=1, keepdims=True)
        ) / (np.std(sorted_valid_traces, axis=1, keepdims=True) + 1e-9)

        im = axs[1].imshow(
            z_traces,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            extent=[time_axis[0], time_axis[-1], 0, len(valid_sort_idx)],
        )

        axs[1].axvline(0, color="white", linestyle="--", lw=1.5, alpha=0.8)

        axs[1].set_title(
            f"Z-Scored Firing Rates (Valid n={len(valid_sort_idx)})", fontweight="bold"
        )
        axs[1].set_xlabel(f"Time from {event_name} (s)")
        axs[1].set_ylabel("Neurons (Sorted by activation)")

        cbar = plt.colorbar(im, ax=axs[1], pad=0.02)
        cbar.set_label("Z-score", rotation=270, labelpad=15)

        plt.tight_layout()
        plt.show()

    def add_sleep_scoring(self, force: bool = False) -> Dict[str, Any]:
        if (
            hasattr(self.DataHelper, "sleep_scoring")
            and isinstance(self.DataHelper.sleep_scoring, LazySleepScoring)
            and not force
        ):
            return self.DataHelper.sleep_scoring

        self.DataHelper.add_sleep_scoring(
            force=force,
            folder=self.DataHelper.folder,
            network_path=self.network_path,
        )
        return self.DataHelper.sleep_scoring

    @property
    def sleep_scoring(self) -> Dict[str, Any]:
        """Lazy accessor for sleep scoring."""
        if not hasattr(self, "_sleep_scoring") or self._sleep_scoring is None:
            self._sleep_scoring = LazySleepScoring(
                folder_path=self.DataHelper.folder,
                fallback_network_path=getattr(self, "network_path", None),
            )
        return self._sleep_scoring

    def analyse_sleep_ephys(
        self,
        winMS: int = 108,
        reactivation_tsd: Optional[Tsd] = None,
        model_metric_key: str = "Hn",
        transition_window_sec: float = 120.0,
        bin_size_sec: float = 5.0,
        drowsiness_window_sec: float = 180.0,
    ) -> Dict[str, Any]:
        """Run sleep-state analysis for a single mouse.

        This analyses ripple rates, reactivation statistics (if provided),
        model scalar outputs (e.g., Hn/maxp), and drowsiness trends before NREM.
        """
        if winMS not in self.timeWindows:
            raise ValueError(
                f"winMS {winMS} not found in available windows: {self.timeWindows}"
            )
        from neuroencoders.resultAnalysis.ephys_sleep_analysis import (
            SleepAnalysisConfig,
            SleepEphysAnalyser,
        )

        analyser = SleepEphysAnalyser(
            SleepAnalysisConfig(
                transition_window_sec=transition_window_sec,
                bin_size_sec=bin_size_sec,
                drowsiness_window_sec=drowsiness_window_sec,
            )
        )
        return analyser.analyse_mouse(
            mouse_results=self,
            reactivation_tsd=reactivation_tsd,
            winMS=winMS,
            model_metric_key=model_metric_key,
        )

    def plot_reactivation_id(
        self,
        rs_metric="rate",
        dir: Optional[str] = None,
        plot_core_cells: bool = False,
        use_pc_only: bool = False,
        **kwargs,
    ):
        # --- 1. Compute Reactivations ---
        session_key = f"M{self.mouse_name}{self.manipe}_{self.manipe}"
        interval_minutes = kwargs.pop("interval_minutes", 75)
        n_bins_2d = kwargs.pop("n_bins_2d", 20)
        threshold_val = kwargs.pop("threshold_val", None)
        threshold_sd = kwargs.pop("threshold_sd", DEFAULT_THRESHOLD_SD)

        winMS = kwargs.pop("winMS", 30)
        match_winMS = kwargs.pop("match_winMS", 100)

        df = kwargs.pop("df", self.convert_to_df(redo=kwargs.pop("redo", False))).copy()
        if "results" not in df.columns:
            df["results"] = self

        # Template 1: Wake/Conditioning
        try:
            react_cond = AssemblyReactivationPipeline().compute_assembly_reactivation(
                df,
                template_period="cond",
                subtask="ripples",
                winMS=winMS,
                match_winMS=match_winMS,
                use_pc_only=use_pc_only,
                **kwargs,
            )[session_key]
        except KeyError:
            warn(
                f"Session key {session_key} not found in reactivation results. Returning..."
            )
            return

        # Template 2: Sleep Ripples
        react_sleep = AssemblyReactivationPipeline().compute_assembly_reactivation(
            df,
            template_period="post_sleep",
            subtask="ripples+sws",
            winMS=winMS,
            match_winMS=match_winMS,
            use_pc_only=use_pc_only,
            interval_minutes=interval_minutes,
            **kwargs,
        )[session_key]

        # --- 2. Prep Epochs & Data ---
        hab_pre_ep = self.hab.union(self.full_pre).union(self.pre).union(self.cond)
        ep_sel_pre = react_cond["epochs"]["pre_sleep"]
        ep_sel_post = react_cond["epochs"]["post_sleep"].intersect(
            self.DataHelper.get_sws_epochs()
        )

        pos_tsd = TsdFrame(
            self.DataHelper.fullBehavior["positionTime"].flatten(),
            self.DataHelper.fullBehavior["Positions"][:, :2],
        )

        # Active vs All Epochs
        t = self.DataHelper.fullBehavior["positionTime"].flatten()
        d = self.DataHelper.fullBehavior["Speed"].flatten()
        if t.shape[0] == d.shape[0] + 1:
            t = t[1:]  # Align time and speed arrays if needed

        speed_tsd = TsdFrame(t=t, d=d)
        speed_df = speed_tsd.as_dataframe()
        rolling_median = speed_df.rolling(window=5, center=True, min_periods=1).median()
        smoothed_speed = Tsd(
            rolling_median.index.values,
            rolling_median.values.flatten(),
            time_support=speed_tsd.time_support,
        )
        mov_epochs = (
            smoothed_speed.threshold(3, "aboveequal")
            .time_support.merge_close_intervals(0.2)
            .drop_short_intervals(1)
        )
        freeze_epochs = self.DataHelper.get_freeze_epochs().intersect(hab_pre_ep)
        ep_no_immobility = hab_pre_ep.intersect(mov_epochs)
        ep_immobility = hab_pre_ep.set_diff(mov_epochs)
        target_eps = [ep_no_immobility, ep_immobility]
        epoch_labels = ["Active", "Immobile"]

        allowed_mask = self.get_allowed_mask_for_bin_size(n_bins_2d, n_bins_2d)

        # --- 3. Evaluate and Sort Assemblies ---
        top_cond_rs = get_assemblies(
            react_cond,
            ep_sel_pre,
            ep_sel_post,
            rs_metric,
            threshold_val,
            threshold_sd,
            sort_by="rs",
        )
        top_sleep_rs = get_assemblies(
            react_sleep,
            ep_sel_pre,
            ep_sel_post,
            rs_metric,
            threshold_val,
            threshold_sd,
            sort_by="rs",
        )
        first_cond_var = get_assemblies(
            react_cond,
            ep_sel_pre,
            ep_sel_post,
            rs_metric,
            threshold_val,
            threshold_sd,
            sort_by="variance",
        )
        first_sleep_var = get_assemblies(
            react_sleep,
            ep_sel_pre,
            ep_sel_post,
            rs_metric,
            threshold_val,
            threshold_sd,
            sort_by="variance",
        )

        plot_configs = [
            (
                "Cond SWRs\n" + r"(Top $\mathbf{\Delta RS = post - pre}$)",
                top_cond_rs,
                react_cond,
                0,
            ),
            (
                "Sleep SWRs\n" + r"(Top $\mathbf{\Delta RS = post - pre}$)",
                top_sleep_rs,
                react_sleep,
                1,
            ),
            (
                "Cond SWRs\n" + r"$(\mathbf{\% Explained Var})$",
                first_cond_var,
                react_cond,
                2,
            ),
            (
                "Sleep SWRs\n" + r"$(\mathbf{\% Explained Var})$",
                first_sleep_var,
                react_sleep,
                3,
            ),
        ]

        # =====================================================================
        # OPTION A: PLOT INDIVIDUAL CORE CELL PLACE FIELDS
        # =====================================================================
        if plot_core_cells:
            spike_data = self.DataHelper.get_spike_data()
            is_pc = {k: True for k in spike_data.keys()}

            if use_pc_only:
                print(
                    "Using only putative pyramidal cells for core cell place field plots."
                )
                neuron_classif = self.DataHelper.get_neuron_classifications()
                if isinstance(neuron_classif, dict):
                    is_pc = {k: ("PC" in str(v)) for k, v in neuron_classif.items()}
                else:
                    is_pc = {
                        k: ("PC" in str(v))
                        for k, v in zip(spike_data.keys(), neuron_classif)
                    }

            # Gather core cells for Top 3 Wake & Top 3 Sleep by RS (Rows 0 and 1 only to avoid gigantic plots)
            core_configs = [plot_configs[0], plot_configs[1]]
            all_assemblies_to_plot = []
            max_cells = 0

            for condition_name, assemblies, react_dict, _ in core_configs:
                cell_ids = react_dict.get("cell_ids", list(spike_data.keys()))
                all_weights = react_dict["eigenvectors"]

                for rank, (pc_idx, delta_rs, rs_tsd) in enumerate(assemblies[:3]):
                    w = all_weights[:, pc_idx].copy()
                    if np.abs(np.min(w)) > np.max(w):
                        w = -w

                    th_w = 1.0 / np.sqrt(max(len(w), 1))
                    core_indices = np.where(w > th_w)[0]

                    valid_core = []
                    for idx in core_indices:
                        c_id = cell_ids[idx]
                        if is_pc.get(c_id, False):
                            valid_core.append((c_id, w[idx]))

                    valid_core.sort(key=lambda x: x[1], reverse=True)  # Sort by weight
                    max_cells = max(max_cells, len(valid_core))

                    all_assemblies_to_plot.append(
                        {
                            "cond_name": condition_name,
                            "rank": rank + 1,
                            "pc_idx": pc_idx,
                            "core_cells": valid_core,
                        }
                    )

            if max_cells == 0:
                print(
                    "No core cells found matching the criteria (try use_pc_only=False)."
                )
                return

            n_rows = len(all_assemblies_to_plot)
            fig, axes = plt.subplots(
                n_rows, max_cells, figsize=(3.5 * max_cells, 3.5 * n_rows)
            )
            if n_rows == 1:
                axes = np.array([axes])
            if max_cells == 1:
                axes = axes.reshape(-1, 1)

            fig.suptitle(
                f"M{self.mouse_name} {self.manipe} - Core Cell Place Fields\n(use_pc_only={use_pc_only})",
                fontsize=16,
                fontweight="bold",
            )

            # Compute Place Fields on Active Epochs Only
            target_ep = ep_no_immobility

            for r, asm_info in enumerate(all_assemblies_to_plot):
                core_cells = asm_info["core_cells"]
                for c in range(max_cells):
                    ax = axes[r, c]
                    if c < len(core_cells):
                        c_id, weight = core_cells[c]
                        spikes = TsGroup({c_id: spike_data[c_id]})

                        tc_2d = compute_tuning_curves(
                            data=spikes,
                            features=pos_tsd,
                            epochs=target_ep,
                            bins=n_bins_2d,
                            range=[(0, 1), (0, 1)],
                        )
                        tc_2d = tc_2d.copy()
                        tc_2d.values = gaussian_filter_nan(
                            tc_2d.values, sigma=(0, 1, 1)
                        )

                        rate_map = tc_2d.values[0].T
                        rate_map[~allowed_mask] = np.nan

                        im = ax.imshow(
                            rate_map,
                            origin="lower",
                            extent=[0, 1, 0, 1],
                            cmap="cmc.batlow",
                        )
                        ax.set_title(f"Cell {c_id} (W={weight:.2f})", fontsize=10)
                        ax.set_xticks([])
                        ax.set_yticks([])

                        if c == 0:
                            ax.set_ylabel(
                                f"{asm_info['cond_name']} #{asm_info['rank']}\n(PC {asm_info['pc_idx']})",
                                fontweight="bold",
                            )
                    else:
                        ax.axis("off")

        # =====================================================================
        # OPTION B: STANDARD REACTIVATION ID CARD (Assembly Rate Maps)
        # =====================================================================
        else:
            n_neurons = react_cond["eigenvectors"].shape[0]

            fig = plt.figure(figsize=(24, 22))
            fig.suptitle(
                f"M{self.mouse_name} {self.manipe} ID Card and RS\n(N = {n_neurons} Identifed Neurons)",
                fontsize=16,
                fontweight="bold",
            )
            gs = fig.add_gridspec(10, 5, height_ratios=[3, 3, 2, 3, 1, 1, 3, 3, 3, 3])

            axs_behav = gs[:2, :].subgridspec(2, 5).subplots()
            self.summary_behavior(self.DataHelper, axs=axs_behav, show=False)

            axs_freeze = gs[3:5, :].subgridspec(2, 5).subplots()
            self.summary_freezing(self.DataHelper, axs=axs_freeze, show=False)

            axs_maps = gs[6:, :].subgridspec(4, 8, hspace=0.6, wspace=0.3).subplots()

            for condition_name, assemblies, react_dict, row_idx in plot_configs:
                maps_for_averaging = {0: [], 1: []}

                axs_maps[row_idx, 0].set_ylabel(
                    condition_name,
                    fontsize=9,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                )

                for rank, (pc_idx, delta_rs, rs_tsd) in enumerate(assemblies[:3]):
                    base_tsd_for_th = rs_tsd.restrict(
                        react_dict["epochs"].get("pre_sleep", ep_sel_pre)
                    )
                    benchenane_th = np.nanmean(
                        base_tsd_for_th.values
                    ) + threshold_sd * np.nanstd(base_tsd_for_th.values)

                    for col_offset, (ep_label, target_ep) in enumerate(
                        zip(epoch_labels, target_eps)
                    ):
                        ax_idx = rank * 2 + col_offset
                        ax = axs_maps[row_idx, ax_idx]
                        rs_target = rs_tsd.restrict(target_ep)

                        current_map = compute_and_plot_spatial_map(
                            rs_target,
                            pos_tsd,
                            target_ep,
                            ax,
                            benchenane_th,
                            n_bins_2d,
                            allowed_mask,
                        )
                        maps_for_averaging[col_offset].append(current_map)
                        ep_bold = ep_label.replace(" ", r"\ ")
                        ax.set_title(
                            f"{condition_name} - #{rank + 1} - $\\mathbf{{{ep_bold}}}$",
                            fontsize=8,
                            pad=4,
                        )

                for col_offset, ep_label in enumerate(epoch_labels):
                    ax_avg_idx = 3 * 2 + col_offset
                    ax_avg = axs_maps[row_idx, ax_avg_idx]

                    if len(maps_for_averaging[col_offset]) > 0:
                        mean_map = np.nanmean(maps_for_averaging[col_offset], axis=0)
                        mean_map[~allowed_mask] = np.nan
                        ax_avg.imshow(
                            mean_map,
                            origin="lower",
                            extent=[0, 1, 0, 1],
                            cmap="cmc.batlow",
                        )

                    ax_avg.set_xticks([])
                    ax_avg.set_yticks([])
                    ax_avg.set_title(
                        f"{condition_name}\nMEAN {ep_label}",
                        fontsize=10,
                        fontweight="bold",
                        color="darkred",
                    )

        # Save and Show (Common for both options)
        if dir is not None:
            suffix = "_CoreCells" if plot_core_cells else ""
            suffix = f"{suffix}_PCOnly" if use_pc_only else suffix
            filename = f"M{self.mouse_name}{self.manipe}_RS_ID_{rs_metric}{suffix}"
            plt.savefig(os.path.join(dir, filename + ".png"), dpi=300)
            plt.savefig(os.path.join(dir, filename + ".svg"), dpi=300)

        plt.show()

    def compare_wake_sleep_swrs(
        self,
        winMS: int = 30,
        match_winMS: int = 100,
        interval_minutes: int = 75,
        use_pc_only: bool = False,
        threshold_sd: float = 3.0,
        sim_threshold: float = 0.6,
        plot: bool = False,
        n_bins_2d: int = 20,
        **kwargs,
    ):
        """Compare Wake (cond) vs. Sleep (post_sleep) SWR assemblies on content, rate, and space."""
        session_key = f"M{self.mouse_name}{self.manipe}_{self.manipe}"
        df = kwargs.pop("df", self.convert_to_df(redo=False)).copy()
        if "results" not in df.columns:
            df["results"] = self

        # 1. Compute both templates with identical cell filtering
        pipeline = AssemblyReactivationPipeline()
        react_wake = pipeline.compute_assembly_reactivation(
            df,
            template_period="cond",
            subtask="ripples",
            winMS=winMS,
            match_winMS=match_winMS,
            use_pc_only=use_pc_only,
            **kwargs,
        )[session_key]

        react_sleep = pipeline.compute_assembly_reactivation(
            df,
            template_period="post_sleep",
            subtask="ripples+sws",
            winMS=winMS,
            match_winMS=match_winMS,
            interval_minutes=interval_minutes,
            use_pc_only=use_pc_only,  # <-- keep identical to react_wake
            **kwargs,
        )[session_key]

        # Align neurons in case cell_ids differ in order
        common_cells = [
            c for c in react_wake["cell_ids"] if c in react_sleep["cell_ids"]
        ]
        idx_w = [react_wake["cell_ids"].index(c) for c in common_cells]
        idx_s = [react_sleep["cell_ids"].index(c) for c in common_cells]

        W_wake = react_wake["weights"][idx_w, :]  # (N_neurons, k_wake)
        W_sleep = react_sleep["weights"][idx_s, :]  # (N_neurons, k_sleep)

        # =========================================================================
        # 1. CONTENT: Subspace CCA (Principal Angles) & Assembly Matching
        # =========================================================================
        # Orthonormalize bases (ICA weights aren't strictly orthogonal)
        U_wake = orth(W_wake)
        U_sleep = orth(W_sleep)

        # SVD of U_wake.T @ U_sleep gives canonical correlations (cosines of principal angles)
        A, cos_angles, Bt = np.linalg.svd(U_wake.T @ U_sleep, full_matrices=False)
        shared_basis_wake = U_wake @ A  # Aligned canonical vectors in wake subspace
        shared_basis_sleep = (
            U_sleep @ Bt.T
        )  # Aligned canonical vectors in sleep subspace

        # Pairwise cosine similarity between individual ICA assemblies
        W_wake_norm = W_wake / (np.linalg.norm(W_wake, axis=0, keepdims=True) + 1e-12)
        W_sleep_norm = W_sleep / (
            np.linalg.norm(W_sleep, axis=0, keepdims=True) + 1e-12
        )
        sim_matrix = np.abs(W_wake_norm.T @ W_sleep_norm)

        # Optimal 1-to-1 matching (Hungarian algorithm)
        row_ind, col_ind = linear_sum_assignment(-sim_matrix)
        shared_pairs = [
            (r, c, sim_matrix[r, c])
            for r, c in zip(row_ind, col_ind)
            if sim_matrix[r, c] >= sim_threshold
        ]
        matched_w = {r for r, _, _ in shared_pairs}
        matched_s = {c for _, c, _ in shared_pairs}
        wake_only_idx = [i for i in range(W_wake.shape[1]) if i not in matched_w]
        sleep_only_idx = [j for j in range(W_sleep.shape[1]) if j not in matched_s]

        # =========================================================================
        # 2. RATE: Cross-Condition Reactivation Rate During SWRs
        # =========================================================================
        ep_pre = react_wake["epochs"]["pre_sleep_sws"]
        ep_wake_swr = react_wake["epochs"]["cond_ripples"]
        ep_sleep_swr = react_wake["epochs"]["post_sleep_sws"].intersect(
            react_wake["epochs"]["ripples"]
        )

        def _compute_swr_rate(rs_tsd, ep_target, ep_baseline):
            base_vals = rs_tsd.restrict(ep_baseline).values
            th = np.nanmean(base_vals) + threshold_sd * np.nanstd(base_vals)
            target_vals = rs_tsd.restrict(ep_target).values
            if len(target_vals) == 0:
                return np.nan
            # Fraction of SWR bins exceeding threshold (or convert to events/min)
            return float(np.mean(target_vals > th))

        rates = {"wake_templates": {}, "sleep_templates": {}}
        for i, rs_tsd in react_wake["rs"].items():
            rates["wake_templates"][i] = {
                "in_wake_swr": _compute_swr_rate(rs_tsd, ep_wake_swr, ep_pre),
                "in_sleep_swr": _compute_swr_rate(rs_tsd, ep_sleep_swr, ep_pre),
                "category": "shared" if i in matched_w else "wake_only",
            }
        for j, rs_tsd in react_sleep["rs"].items():
            rates["sleep_templates"][j] = {
                "in_wake_swr": _compute_swr_rate(rs_tsd, ep_wake_swr, ep_pre),
                "in_sleep_swr": _compute_swr_rate(rs_tsd, ep_sleep_swr, ep_pre),
                "category": "shared" if j in matched_s else "sleep_only",
            }
        # =========================================================================
        # 3. SPATIAL LOCATION: Compare Maps of Shared vs. Wake-Only vs. Sleep-Only
        # =========================================================================
        spatial_corrs = []
        mean_maps = {}

        if plot:
            # Prep position and behavioral epochs (same as plot_reactivation_id)
            hab_pre_ep = self.hab.union(self.full_pre).union(self.pre).union(self.cond)
            pos_tsd = TsdFrame(
                self.DataHelper.fullBehavior["positionTime"].flatten(),
                self.DataHelper.fullBehavior["Positions"][:, :2],
            )

            t = self.DataHelper.fullBehavior["positionTime"].flatten()
            d = self.DataHelper.fullBehavior["Speed"].flatten()
            if t.shape[0] == d.shape[0] + 1:
                t = t[1:]
            speed_tsd = TsdFrame(t=t, d=d)
            rolling_median = (
                speed_tsd.as_dataframe()
                .rolling(window=5, center=True, min_periods=1)
                .median()
            )
            smoothed_speed = Tsd(
                rolling_median.index.values,
                rolling_median.values.flatten(),
                time_support=speed_tsd.time_support,
            )
            mov_epochs = (
                smoothed_speed.threshold(3, "aboveequal")
                .time_support.merge_close_intervals(0.2)
                .drop_short_intervals(1)
            )
            ep_active = hab_pre_ep.intersect(mov_epochs)
            ep_freeze = self.DataHelper.get_freeze_epochs().intersect(hab_pre_ep)
            ep_immobile = hab_pre_ep.set_diff(mov_epochs)
            target_eps = {"Active": ep_active, "Immobile": ep_immobile}
            allowed_mask = self.get_allowed_mask_for_bin_size(n_bins_2d, n_bins_2d)

            # Helper to compute a map using your existing function without cluttering the final figure
            def _get_map(rs_tsd, target_ep):
                base_vals = rs_tsd.restrict(ep_pre).values
                th = np.nanmean(base_vals) + threshold_sd * np.nanstd(base_vals)
                fig_tmp, ax_tmp = plt.subplots()
                rate_map = compute_and_plot_spatial_map(
                    rs_tsd.restrict(target_ep),
                    pos_tsd,
                    target_ep,
                    ax_tmp,
                    th,
                    n_bins_2d,
                    allowed_mask,
                )
                plt.close(fig_tmp)
                return rate_map

            def _map_corr(m1, m2):
                valid = allowed_mask & ~np.isnan(m1) & ~np.isnan(m2)
                if (
                    np.sum(valid) < 5
                    or np.std(m1[valid]) == 0
                    or np.std(m2[valid]) == 0
                ):
                    return np.nan
                return float(pearsonr(m1[valid], m2[valid])[0])

            # Compute maps for each group
            groups = {
                "Shared (Wake)": [(react_wake["rs"][i], i) for i in matched_w],
                "Shared (Sleep)": [(react_sleep["rs"][j], j) for j in matched_s],
                "Wake-Only": [(react_wake["rs"][i], i) for i in wake_only_idx],
                "Sleep-Only": [(react_sleep["rs"][j], j) for j in sleep_only_idx],
            }

            raw_maps = {g: {ep: [] for ep in target_eps} for g in groups}
            for g_name, items in groups.items():
                for ep_name, ep in target_eps.items():
                    for rs_tsd, _ in items:
                        raw_maps[g_name][ep_name].append(_get_map(rs_tsd, ep))
                    if len(raw_maps[g_name][ep_name]) > 0:
                        m_avg = np.nanmean(raw_maps[g_name][ep_name], axis=0)
                        m_avg[~allowed_mask] = np.nan
                    else:
                        m_avg = np.full((n_bins_2d, n_bins_2d), np.nan)
                    mean_maps.setdefault(g_name, {})[ep_name] = m_avg

            # 2D Pearson correlation for each matched (Wake, Sleep) pair
            for k, (w_idx, s_idx, w_sim) in enumerate(shared_pairs):
                r_act = _map_corr(
                    raw_maps["Shared (Wake)"]["Active"][k],
                    raw_maps["Shared (Sleep)"]["Active"][k],
                )
                r_frz = _map_corr(
                    raw_maps["Shared (Wake)"]["Immobile"][k],
                    raw_maps["Shared (Sleep)"]["Immobile"][k],
                )
                spatial_corrs.append(
                    {
                        "wake_idx": w_idx,
                        "sleep_idx": s_idx,
                        "weight_sim": w_sim,
                        "r_active": r_act,
                        "r_freezing": r_frz,
                    }
                )

            # --- Build Summary Figure ---
            fig = plt.figure(figsize=(16, 9))
            fig.suptitle(
                f"M{self.mouse_name} {self.manipe} — Wake vs. Sleep SWR Comparison",
                fontsize=14,
                fontweight="bold",
            )
            gs = fig.add_gridspec(
                3, 4, height_ratios=[1.1, 1, 1], hspace=0.45, wspace=0.3
            )

            # Row 0: Similarity Matrix & Canonical Correlations
            ax_sim = fig.add_subplot(gs[0, :2])
            im_sim = ax_sim.imshow(
                sim_matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto"
            )
            ax_sim.set_title("ICA Weight Cosine Similarity")
            ax_sim.set_xlabel("Sleep SWR Assemblies")
            ax_sim.set_ylabel("Wake SWR Assemblies")
            plt.colorbar(im_sim, ax=ax_sim, fraction=0.046, pad=0.04)

            ax_cca = fig.add_subplot(gs[0, 2:])
            ax_cca.bar(range(1, len(cos_angles) + 1), cos_angles, color="steelblue")
            ax_cca.axhline(
                sim_threshold,
                color="crimson",
                linestyle="--",
                label=f"th={sim_threshold}",
            )
            ax_cca.set_ylim(0, 1.05)
            ax_cca.set_title("Subspace CCA (Principal Angle Cosines)")
            ax_cca.set_xlabel("Canonical Dimension")
            ax_cca.set_ylabel(r"$\cos(\theta)$")
            ax_cca.legend()

            # Rows 1 & 2: Mean Spatial Maps (Active & Immobile)
            group_names = ["Shared (Wake)", "Shared (Sleep)", "Wake-Only", "Sleep-Only"]
            for row_idx, ep_name in enumerate(["Active", "Immobile"], start=1):
                for col_idx, g_name in enumerate(group_names):
                    ax = fig.add_subplot(gs[row_idx, col_idx])
                    m_avg = mean_maps[g_name][ep_name]
                    ax.imshow(
                        m_avg, origin="lower", extent=[0, 1, 0, 1], cmap="cmc.batlow"
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])

                    n_asm = len(groups[g_name])
                    title = f"{g_name} (n={n_asm})" if row_idx == 1 else ""
                    if g_name == "Shared (Sleep)" and len(spatial_corrs) > 0:
                        key = "r_active" if ep_name == "Active" else "r_freezing"
                        mean_r = np.nanmean([c[key] for c in spatial_corrs])
                        title += (
                            f"\nmean r={mean_r:.2f}"
                            if title
                            else f"mean r={mean_r:.2f}"
                        )
                    if title:
                        ax.set_title(title, fontsize=10, fontweight="bold")
                    if col_idx == 0:
                        ax.set_ylabel(ep_name, fontsize=11, fontweight="bold")

            plt.show()

        return {
            "canonical_corrs": cos_angles,  # Subspace CCA similarity (1 = identical, 0 = orthogonal)
            "sim_matrix": sim_matrix,  # (k_wake, k_sleep) ICA weight cosine similarity
            "shared_pairs": shared_pairs,  # List of (wake_idx, sleep_idx, similarity)
            "wake_only_idx": wake_only_idx,
            "sleep_only_idx": sleep_only_idx,
            "rates": rates,
            "react_wake": react_wake,
            "react_sleep": react_sleep,
            "shared_basis_wake": shared_basis_wake,
            "shared_basis_sleep": shared_basis_sleep,
        }


class Results_Loader(TuningCurvesPlotter):
    """
    Class to load results from several Mouse_Results object.
    Will create a dict and a pandas DataFrame with the results.
    """

    @classmethod
    def from_pickle(cls, path: str) -> "Results_Loader":
        """
        Load Results_Loader object from a pickle file.

        Args:
            path: Path to the pickle file
        Returns:
            Results_Loader object
        """
        import dill as pickle

        with open(path, "rb") as f:
            obj = pickle.load(f)

        print(f"Results_Loader object loaded from {path}")
        return obj

    def __init__(
        self,
        dir: pd.DataFrame,
        mice_nb: Optional[List[str]] = None,
        mice_manipes: Optional[List[str]] = None,
        timeWindows: Optional[List[int]] = None,
        phases=None,
        exp_indices: Optional[List[int]] = None,
        **kwargs,
    ):
        """
        Initialize Results_Loader with a DataFrame containing mouse results paths.

        Args:
            dir (pd.DataFrame): PathForExperiments DataFrame with columns for folder Results, mouse names, manipes, network paths, etc.
            mice_nb (List[str]): List of mouse numbers to filter results.
            mice_manipes (List[str]): List of manipes to filter results.
            timeWindows (List[int]): List of time windows in milliseconds to filter results. If None, uses all available windows.
            phase (str or List[str]): Phase of the experiment to filter results. If None, uses 'all' as default.

        keyword Args for Mouse_Results and ANN init:
            dict (dict): Dictionary to store results, default is empty.
            df (pd.DataFrame): DataFrame to store results, default is empty.
            If both of these are provided, the dict will be used to initialize the Mouse_Results objects.
            target (str): Target for the results, default is 'pos'. This can be 'pos', 'LinAndDirection', or any other target you want to analyse.
            load_trainers_at_init (bool): Whether to load trainers at initialization. Default is True.
            which (str): Type of trainer to load ('ann', 'bayes', or 'both'). Default is 'both'.
            deviceName (str): Device to use for training ('gpu' or 'cpu'). Default is 'gpu'.
            nEpochs (int): Number of epochs to consider for the ANN.
            isTransformer (bool): Whether to use a transformer model for the ANN. Default is False.
            batch_size (int): Batch size for training the ANN. Default is 64.
            transform_w_log (bool): Whether to apply a logarithmic transformation to the ann loss. Default is False.


        """
        super().__init__()
        self.Dir = dir
        self.all_spikes = None

        self.init_kwargs = kwargs
        self.results_dict = kwargs.get("dict", {})

        if "nameExp" in dir.columns:
            self.nameExp = dir.nameExp.unique().tolist()
        else:
            self.nameExp = "Network"

        # Parse filter parameters
        self.mice_nb = (
            [int(m) for m in mice_nb]
            if mice_nb is not None
            else dir.name.str.extract(r"(\d+)").astype(int)[0].tolist()
        )
        self.mice_manipes = (
            [str(m)[:1].upper() + str(m)[1:] for m in mice_manipes]
            if mice_manipes is not None
            else dir.manipe.str.extract(r"(\w+)").astype(str)[0].tolist()
        )
        self.exp_indices = (
            exp_indices
            if exp_indices is not None
            else np.zeros(len(self.mice_nb), dtype=int).tolist()
        )

        self.timeWindows = timeWindows if timeWindows is not None else "all"
        self.phases = phases if phases is not None else ["all"]
        if not isinstance(self.phases, list):
            self.phases = [self.phases]

        self.suffixes = [f"_{p}" for p in self.phases]
        self.mice_names = [
            f"M{nb}{manipe}" for nb, manipe in zip(self.mice_nb, self.mice_manipes)
        ]

        if (
            "df" in kwargs
            and isinstance(kwargs["df"], pd.DataFrame)
            and not kwargs["df"].empty
        ):
            self.results_df = kwargs["df"]
        else:
            self.results_df = self.convert_to_df()

    def analyse_sleep_ephys(
        self,
        winMS: int = 108,
        rs_source: str = "spikes",
        template_period: str = "cond",
        session_data: Optional[Dict[str, Any]] = None,
        num_templates: int = 1,
        template_idx: int = 0,
        model_metric_key: str = "Hn",
        transition_window_sec: float = 120.0,
        bin_size_sec: float = 5.0,
        drowsiness_window_sec: float = 180.0,
    ) -> Dict[str, Any]:
        """Run cohort-level sleep-state analysis across loaded mice.

        Args:
            winMS: Decoder window in ms.
            rs_source: "spikes" (ephys PCA) or "latent" (model latent PCA).
            template_period: Template period used for PCA/reactivation computation.
            num_templates: Number of templates to compute upstream.
            template_idx: Template index to analyse in downstream summaries.
            model_metric_key: Scalar model metric to analyse (e.g., "Hn", "maxp").
        """
        from neuroencoders.resultAnalysis.ephys_sleep_analysis import (
            SleepAnalysisConfig,
            SleepEphysAnalyser,
        )

        if winMS not in self.timeWindows:
            raise ValueError(
                f"winMS {winMS} not found in available windows: {self.timeWindows}"
            )

        analyser = SleepEphysAnalyser(
            SleepAnalysisConfig(
                transition_window_sec=transition_window_sec,
                bin_size_sec=bin_size_sec,
                drowsiness_window_sec=drowsiness_window_sec,
            )
        )
        return analyser.analyse_loader(
            results_loader=self,
            winMS=winMS,
            rs_source=rs_source,
            template_period=template_period,
            session_data=session_data,
            num_templates=num_templates,
            template_idx=template_idx,
            model_metric_key=model_metric_key,
        )

    def convert_to_df(
        self, redo: bool = False, disable: bool = False, n_jobs: int = -1
    ) -> pd.DataFrame:
        """Aggregates all mouse experiments into a global MultiIndexed results_df in parallel.

        Parallelized by mouse across CPU cores using joblib with a tqdm progress bar.
        """
        if (
            hasattr(self, "results_df")
            and not redo
            and isinstance(self.results_df, pd.DataFrame)
            and not self.results_df.empty
        ):
            print("Results DataFrame already exists. Use redo=True to recreate it.")
            return self.results_df

        if self.results_dict:
            result_frames = []
            for name_exp, mice in self.results_dict.items():
                for mouse_name, phases in mice.items():
                    for phase, result in phases.items():
                        result_df = result.convert_to_df(redo=redo, disable=disable)
                        if result_df is None or result_df.empty:
                            continue
                        result_df = result_df.copy()
                        result_df["nameExp"] = name_exp
                        result_df["mouse_name"] = mouse_name
                        result_df["phase"] = phase
                        result_df["results"] = result
                        result_frames.append(result_df)

            if result_frames:
                self.results_df = pd.concat(result_frames, ignore_index=True)
            else:
                self.results_df = pd.DataFrame()
            return self.results_df

        template_phase = getattr(self, "template", "pre")
        windows = (
            self.timeWindows
            if isinstance(self.timeWindows, list)
            else [self.timeWindows]
        )

        mouse_tasks = []

        for i, (m_nb, m_manipe, m_full, e_idx) in enumerate(
            zip(self.mice_nb, self.mice_manipes, self.mice_names, self.exp_indices)
        ):
            if len(self.Dir) == len(self.mice_nb) and "nameExp" in self.Dir.columns:
                m_nameExp = self.Dir["nameExp"].iloc[i]
            else:
                match = self.Dir[
                    (self.Dir["name"].astype(str).str.contains(str(m_nb), na=False))
                    & (
                        self.Dir["manipe"]
                        .astype(str)
                        .str.contains(m_manipe, case=False, na=False)
                    )
                ]
                if not match.empty and "nameExp" in match.columns:
                    m_nameExp = match.iloc[0]["nameExp"]
                else:
                    m_nameExp = (
                        self.nameExp[0]
                        if isinstance(self.nameExp, list)
                        else self.nameExp
                    )
            mouse_tasks.append((m_nb, m_manipe, m_full, e_idx, m_nameExp))

        # Wrap delayed generator with tqdm
        nested_dfs = Parallel(n_jobs=n_jobs, batch_size=1)(
            delayed(_process_single_mouse)(
                mouse_nb=m_nb,
                manipe=m_manipe,
                mouse_full_name=m_full,
                exp_index=e_idx,
                Dir=self.Dir,
                nameExp=m_nameExp,
                suffixes=self.suffixes,
                phases=self.phases,
                timeWindows=windows,
                template_phase=template_phase,
                redo=redo,
                disable=disable,
                **self.init_kwargs,
            )
            for m_nb, m_manipe, m_full, e_idx, m_nameExp in tqdm(
                mouse_tasks,
                desc="Converting Mice to DataFrame",
                disable=disable,
            )
        )

        # Flatten nested DataFrame lists
        df_list = [df for mouse_list in nested_dfs for df in mouse_list]

        if not df_list:
            self.results_df = pd.DataFrame()
            return self.results_df

        # Concatenate into master DataFrame & restore MultiIndex
        master_df = pd.concat(df_list, ignore_index=True)
        index_keys = ["nameExp", "mouse_name", "manipe", "phase", "winMS"]
        actual_index_keys = [k for k in index_keys if k in master_df.columns]

        self.results_df = master_df.set_index(actual_index_keys)
        return self.results_df

    def __getitem__(self, key):
        """
        Get the results for a specific mouse name and phase.

        Args:
            key (str): Mouse name and phase in the format 'mouse_name_phase'.

        Returns:
            Mouse_Results: The Mouse_Results object for the specified mouse and phase.
        """
        try:
            mouse_name, manipe = key.split("_")
        except ValueError:
            # simply extract M + Number as mouse_name and the rest as phase
            import re

            mouse_name_match = re.match(r"(M\d+)(.*)", key)
            if mouse_name_match:
                mouse_name = mouse_name_match.group(1)
                manipe = mouse_name_match.group(2).lstrip("_")
            else:
                raise ValueError(
                    f"Key '{key}' is not in the expected format 'mouse_name_phase'."
                )

        if (
            self.results_dict is not None
            and isinstance(self.results_dict, dict)
            and len(self.results_dict) > 0
        ):
            for name_exp, mice in self.results_dict.items():
                if mouse_name in mice and manipe in mice[mouse_name]:
                    return mice[mouse_name][manipe]
            else:
                raise KeyError(f"Results for {key} not found.")
        else:
            return self.results_df.xs(
                (mouse_name, manipe), level=("mouse_name", "manipe"), drop_level=False
            )

    def __repr__(self):
        """String representation of the Results_Loader object.

        Returns a clean table summary and a preview of the results DataFrame
        without triggering lazy object resolution.
        """
        result = f"\n{self.__class__.__name__} Object\n"
        result += "=" * 50 + "\n\n"

        headers = ["Names", "Phases", "TimeWindows"]

        # Ensure all data columns are lists (prevents iterating characters of strings like "all")
        mice_names = (
            self.mice_names if isinstance(self.mice_names, list) else [self.mice_names]
        )
        phases = self.phases if isinstance(self.phases, list) else [self.phases]
        time_windows = (
            self.timeWindows
            if isinstance(self.timeWindows, list)
            else [self.timeWindows]
        )

        data_columns = [mice_names, phases, time_windows]

        # Calculate column widths
        col_widths = []
        for header, column in zip(headers, data_columns):
            str_items = [str(item) for item in column] + [header]
            col_widths.append(max(len(item) for item in str_items))

        row_format = " | ".join([f"{{:<{width}}}" for width in col_widths])

        # Table Header
        result += row_format.format(*headers) + "\n"
        result += "-" * (sum(col_widths) + 3 * (len(headers) - 1)) + "\n"

        # Limit table preview to max 10 rows so repr doesn't flood stdout
        max_rows = max(len(col) for col in data_columns)
        display_rows = min(max_rows, 10)

        for i in range(display_rows):
            row_data = []
            for column in data_columns:
                if i < len(column):
                    row_data.append(str(column[i]))
                else:
                    row_data.append("")
            result += row_format.format(*row_data) + "\n"

        if max_rows > 10:
            result += f"... ({max_rows - 10} more rows truncated)\n"

        # DataFrame Section
        result += "\n" + "=" * 50 + "\n"
        result += "DataFrame Head:\n"
        result += "-" * 20 + "\n"

        if (
            hasattr(self, "results_df")
            and isinstance(self.results_df, pd.DataFrame)
            and not self.results_df.empty
        ):
            result += str(self.results_df.head())
        else:
            result += "No dataframe available"

        return result

    def __str__(self):
        """
        String representation of the Results_Loader object.
        """
        return str(self.results_df.head())

    def save(self, path: Optional[str] = None):
        """
        Save the Results_Loader object to a pickle file.

        Args:
            path (str): Path to save the pickle file.
        """
        import dill as pickle

        if path is None:
            path = "results_loader.pkl"

        with open(path, "wb") as f:
            pickle.dump(self, f)

        print(f"Results_Loader object saved to {path}")

    def __add__(self, other):
        """
        Add two Results_Loader objects together.
        This will concatenate the results DataFrames of both objects.

        Args:
            other (Results_Loader): Another Results_Loader object to add.

        Returns:
            Results_Loader: A new Results_Loader object with combined results.
        """
        # Ensure DataFrames exist
        if (
            not hasattr(self, "results_df")
            or self.results_df is None
            or self.results_df.empty
        ):
            self.convert_to_df()
        if (
            not hasattr(other, "results_df")
            or other.results_df is None
            or other.results_df.empty
        ):
            other.convert_to_df()

        # Concatenate DataFrames (resetting index safely to avoid MultiIndex conflicts during concat)
        combined_results_df = pd.concat(
            [self.results_df.reset_index(), other.results_df.reset_index()],
            ignore_index=True,
        )

        # Restore MultiIndex on the combined DataFrame
        index_keys = ["nameExp", "mouse_name", "manipe", "phase", "winMS"]
        actual_index_keys = [k for k in index_keys if k in combined_results_df.columns]
        combined_results_df.set_index(actual_index_keys, inplace=True)

        # Extract unique list of nameExp directly from the combined dataframe
        nameExp = (
            combined_results_df.index.get_level_values("nameExp").unique().tolist()
        )

        # Merge configuration lists safely
        timeWindows = (
            self.timeWindows.copy() + other.timeWindows.copy()
            if isinstance(self.timeWindows, list)
            and isinstance(other.timeWindows, list)
            else "all"
        )
        if isinstance(timeWindows, list):
            timeWindows = list(set(timeWindows))

        phases = (self.phases.copy() if self.phases else []) + (
            other.phases.copy() if other.phases else []
        )
        if isinstance(phases, list):
            phases = list(set(phases))

        mice_nb = list(set(self.mice_nb + other.mice_nb))
        mice_manipes = list(set(self.mice_manipes + other.mice_manipes))

        return Results_Loader(
            dir=pd.concat([self.Dir, other.Dir], ignore_index=True),
            mice_nb=mice_nb,
            mice_manipes=mice_manipes,
            df=combined_results_df,
            nameExp=nameExp,
            timeWindows=timeWindows,
            phases=phases,
        )

    def __iadd__(self, other):
        """
        In-place addition of two Results_Loader objects.
        This will concatenate the results DataFrames of both objects.

        Args:
            other (Results_Loader): Another Results_Loader object to add.

        Returns:
            Results_Loader: The current Results_Loader object with combined results.
        """
        # Ensure DataFrames exist
        if (
            not hasattr(self, "results_df")
            or self.results_df is None
            or self.results_df.empty
        ):
            self.convert_to_df()
        if (
            not hasattr(other, "results_df")
            or other.results_df is None
            or other.results_df.empty
        ):
            other.convert_to_df()

        # Concatenate DataFrames
        self.results_df = pd.concat(
            [self.results_df.reset_index(), other.results_df.reset_index()],
            ignore_index=True,
        )

        # Restore MultiIndex
        index_keys = ["nameExp", "mouse_name", "manipe", "phase", "winMS"]
        actual_index_keys = [k for k in index_keys if k in self.results_df.columns]
        self.results_df.set_index(actual_index_keys, inplace=True)

        # Update internal state properties
        self.nameExp = (
            self.results_df.index.get_level_values("nameExp").unique().tolist()
        )

        self.Dir = pd.concat([self.Dir, other.Dir], ignore_index=True)
        self.mice_nb = list(set(self.mice_nb + other.mice_nb))
        self.mice_manipes = list(set(self.mice_manipes + other.mice_manipes))
        self.mice_names = list(set(self.mice_names + other.mice_names))

        # Merge timeWindows and phases safely
        if isinstance(self.timeWindows, list) and isinstance(other.timeWindows, list):
            self.timeWindows = list(set(self.timeWindows + other.timeWindows))
        else:
            self.timeWindows = "all"

        if self.phases and other.phases:
            self.phases = list(set(self.phases + other.phases))

        return self

    def apply_analysis(self, redo: bool = False, n_jobs: int = -1):
        """Apply common analysis metrics to the results DataFrame."""
        import os

        os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
        current_index_names = list(self.results_df.index.names)

        if "mean_error" in self.results_df.columns and not redo:
            print("Analysis already applied to the DataFrame.")
            return self.results_df

        flat_df = self.results_df.reset_index()

        columns_to_drop = [
            "error",
            "mean_error",
            "lin_error",
            "mean_lin_error",
            "predLossThreshold",
            "error_selected",
            "mean_error_selected",
            "lin_error_selected",
            "mean_lin_error_selected",
            "asymmetry_index_on_selected_predicted",
            "asymmetry_index_on_predicted",
            "true_binary_direction",
            "predicted_binary_direction",
            "training_scalar_index",
            "training_asymmetry_index",
            "real_asymmetry_ratio",
            "predicted_asymmetry_ratio",
            "predicted_asymmetry_ratio_on_selected",
            "predicted_asymmetry_ratio_normalized",
            "selected_predicted_asymmetry_ratio_normalized",
        ]

        if redo:
            flat_df = flat_df.drop(columns=columns_to_drop, errors="ignore")

        def _process_mouse_group(
            mouse_rows: List[Dict[str, Any]],
        ) -> List[Dict[str, Any]]:
            return [_process_row_dict(rec) for rec in mouse_rows]

        mouse_groups = [
            group.to_dict("records")
            for _, group in flat_df.groupby("mouse_name", sort=False)
        ]
        nested_results = Parallel(n_jobs=n_jobs, batch_size=1)(
            delayed(_process_mouse_group)(group) for group in mouse_groups
        )
        computed_rows = [row for group_res in nested_results for row in group_res]

        # Single-batch DataFrame construction
        analysis_df = pd.DataFrame(computed_rows)
        flat_df = pd.concat([flat_df, analysis_df], axis=1)

        # 2. VECTORIZED RATIO CALCULATIONS
        group_keys = ["nameExp", "mouse_name", "manipe", "winMS"]
        group_keys = [k if k in flat_df.columns else "mouse" for k in group_keys]

        training_df = flat_df[flat_df["phase"] == "training"].copy()

        if not training_df.empty and "asymmetry_index" in training_df.columns:
            # Extract scalar value from array cell via fast list comprehension
            training_df["training_scalar_index"] = [
                x.flatten()[0] if isinstance(x, np.ndarray) and x.size > 0 else x
                for x in training_df["asymmetry_index"]
            ]

            training_values = (
                training_df.groupby(group_keys)["training_scalar_index"]
                .first()
                .reset_index()
                .rename(columns={"training_scalar_index": "training_asymmetry_index"})
            )

            flat_df = flat_df.merge(training_values, on=group_keys, how="left")
        else:
            flat_df["training_asymmetry_index"] = np.nan

        train_idx = flat_df["training_asymmetry_index"].replace(0, np.nan)

        # Column/Scalar Array Divisions
        if "asymmetry_index" in flat_df.columns:
            flat_df["real_asymmetry_ratio"] = flat_df["asymmetry_index"] / train_idx
        if "asymmetry_index_on_predicted" in flat_df.columns:
            flat_df["predicted_asymmetry_ratio"] = (
                flat_df["asymmetry_index_on_predicted"] / train_idx
            )
        if "asymmetry_index_on_selected_predicted" in flat_df.columns:
            flat_df["predicted_asymmetry_ratio_on_selected"] = (
                flat_df["asymmetry_index_on_selected_predicted"] / train_idx
            )

        # 3. FAST LIST COMPREHENSION NORMALIZATIONS (Replaces .apply)
        print("Normalizing ratio profiles across nested array channels...")
        if (
            "asymmetry_index_on_predicted" in flat_df.columns
            and "real_asymmetry_ratio" in flat_df.columns
        ):
            flat_df["predicted_asymmetry_ratio_normalized"] = _divide_array_series(
                flat_df["asymmetry_index_on_predicted"], flat_df["real_asymmetry_ratio"]
            )

        if (
            "asymmetry_index_on_selected_predicted" in flat_df.columns
            and "real_asymmetry_ratio" in flat_df.columns
        ):
            flat_df["selected_predicted_asymmetry_ratio_normalized"] = (
                _divide_array_series(
                    flat_df["asymmetry_index_on_selected_predicted"],
                    flat_df["real_asymmetry_ratio"],
                )
            )

        # Expand training_asymmetry_index scalar back to array using fast zip loop
        if "timeNN" in flat_df.columns:
            flat_df["training_asymmetry_index"] = [
                val * np.ones_like(time_arr)
                if isinstance(val, (int, float, np.number))
                and isinstance(time_arr, np.ndarray)
                else val
                for val, time_arr in zip(
                    flat_df["training_asymmetry_index"], flat_df["timeNN"]
                )
            ]

        # Remove duplicate columns and restore MultiIndex
        flat_df = flat_df.loc[:, ~flat_df.columns.duplicated()].copy()

        if current_index_names and not all(x is None for x in current_index_names):
            flat_df.set_index(current_index_names, inplace=True)
        else:
            default_keys = [
                "nameExp",
                "mouse_name",
                "manipe",
                "phase",
                "winMS",
                "mouse",
            ]
            actual_keys = [k for k in default_keys if k in flat_df.columns]
            flat_df.set_index(actual_keys, inplace=True)

        self.results_df = flat_df
        return self.results_df

    def add_breathing(self, redo: bool = False):
        """Add breathing-related metrics lazily to the results DataFrame."""
        if self.results_df is None:
            raise ValueError("Please run evaluate() before adding breathing data.")

        if "breathing_rate" in self.results_df.columns and not redo:
            print("Breathing column already exists. Set redo=True to overwrite.")
            return self.results_df

        # Direct Series iteration (avoids iterrows overhead)
        for idx, df in self.results_df.groupby("mouse_name"):
            res = df[
                "results"
            ].iloc[
                0
            ]  # Computing one Mouse_Results per mouse_name, and then attaching the LazyBreathing proxy to it
            if hasattr(res, "find_session_epochs"):
                res.find_session_epochs()

            # Attach lazy proxy to the Mouse_Results instance
            res.breathing = LazyBreathing(
                data_helper=res.DataHelper,
                time_mask=getattr(res, "time_mask", None),
                network_path=getattr(res, "network_path", None),
            )
            for subres in df["results"][1:]:
                subres.breathing = res.breathing  # Share the same LazyBreathing

        # Attach property proxies to DataFrame columns dynamically if needed
        self.results_df["breathing_rate"] = [
            r.breathing.breathing_rate for r in self.results_df["results"]
        ]
        self.results_df["breathing_power"] = [
            r.breathing.breathing_power for r in self.results_df["results"]
        ]
        self.results_df["lfp_bulb"] = [
            r.breathing.lfp_bulb for r in self.results_df["results"]
        ]
        self.results_df["heart_rate"] = [
            r.breathing.heart_rate for r in self.results_df["results"]
        ]

        return self.results_df

    def add_zone_epoch(self, redo=False):
        if self.results_df is None:
            raise ValueError("Please run evaluate() before adding zone epoch data.")
        if (
            any(f"{zone}_epoch" in self.results_df.columns for zone in ZONELABELS)
            and not redo
        ):
            print("zone_epoch column already exists. Set redo=True to overwrite.")
            return self.results_df

        # Ensure we have the necessary columns to compute zone_epoch
        required_cols = ["results", "timeNN"]

        for col in required_cols:
            if col not in self.results_df.columns:
                raise ValueError(
                    f"Missing required column '{col}' to compute zone_epoch."
                )
        for _, row in self.results_df.iterrows():
            row["results"].DataHelper._compute_zone_epochs()

        for zone in ZONELABELS:
            self.results_df[f"{zone}_epoch"] = self.results_df[
                ["timeNN", "results"]
            ].apply(
                lambda row: (
                    Ts(row["timeNN"])
                    .value_from(getattr(row["results"].DataHelper, f"{zone}_tsd"))
                    .values
                ),
                axis=1,
            )

    def save_to_mat(self, df, path):
        from scipy.io import savemat

        mdict = dict()
        for col in df.drop(columns=["results"], errors="ignore").columns:
            mdict[col] = df[col].to_numpy()
        savemat(os.path.realpath(path), mdict)

    def save_mat_for_each_mouse(self, output_dir: str):
        """
        Saves the processed results DataFrame into .mat files for each mouse.

        Parameters:
        - output_dir: Directory where the .mat files will be saved.
        """
        if self.results_df is None:
            raise ValueError(
                "Results DataFrame is not available. Please run process_results() first."
            )

        # Ensure the output directory exists
        os.makedirs(output_dir, exist_ok=True)
        for mouse_name, group_df in self.results_df.groupby("mouse_name"):
            clean_df = self.get_clean_df(group_df)
            output_path = os.path.join(output_dir, f"{mouse_name}_results.mat")
            self.save_to_mat(clean_df, output_path)

    def _compute_epoch_mask(
        self, df: pd.DataFrame, col_name: str, fetch_method: str, attr_name: str
    ) -> pd.Series:
        """Helper method to dynamically compute an epoch mask column via .apply()"""
        if "results" not in df.columns:
            raise ValueError(
                f"Requested '{col_name}' column but 'results' is not found in the DataFrame."
            )

        def _get_mask(row):
            # 1. Dynamically find and call the fetch method (e.g., get_ripples_epochs)
            fetch_func = getattr(row.results.DataHelper, fetch_method)
            try:
                fetch_func(network_path=row.results.network_path)
            except Exception:
                fetch_func()

            # 2. Dynamically pull the populated attribute (e.g., ripples_epochs)
            epochs = getattr(row.results.DataHelper, attr_name)

            # 3. Compute and return the mask matching timeNN
            return inEpochsMask(row["timeNN"], epochs).flatten()

        return df.apply(_get_mask, axis=1)

    def get_clean_df(
        self,
        df: Optional[pd.DataFrame] = None,
        cols: Optional[list] = None,
        include_sleep: bool = True,
    ) -> pd.DataFrame:
        """Flattens nested variable-length time-series data dynamically based on the
        specific columns requested, ensuring uniform timepoint alignment via
        pynapple.
        """
        if df is None:
            warn(
                "No DataFrame provided to get_clean_df. Using self.results_df. Ensure this is what you intend."
            )
            df = self.results_df.copy()
        else:
            # Avoid mutating the original dataframe passed to the function
            df = df.copy()

        if cols is None:
            cols = list(EXPORT_COLS)
        else:
            cols = list(cols)

        name_time_column = "timeNN"

        # ---------------------------------------------------------
        # 0. Expand "_training" rows with separate Sleep Decoding
        # ---------------------------------------------------------
        first_valid_feat = next(
            (x for x in df["featureTrue"] if isinstance(x, np.ndarray) and x.ndim == 2),
            None,
        )
        n_feat_cols = first_valid_feat.shape[1] if first_valid_feat is not None else 4

        def _unwrap_sleep_array(val, is_2d_feature=False):
            """Unwraps outer list/batch dimension from sleepFigures.resultsNN_phase arrays."""
            if val is None:
                return None
            # If list of per-epoch arrays, concatenate along time axis
            if (
                isinstance(val, list)
                and len(val) > 0
                and isinstance(val[0], (np.ndarray, list))
            ):
                arrs = [np.asarray(v) for v in val if len(v) > 0]
                if not arrs:
                    return np.array([])
                arr = np.concatenate(arrs, axis=0)
            else:
                arr = np.asarray(val)

            if is_2d_feature:
                # e.g. (1, T, 3) -> (T, 3)
                if arr.ndim == 3 and arr.shape[0] == 1:
                    arr = arr[0]
                elif arr.ndim == 3:
                    arr = arr.reshape(-1, arr.shape[-1])
                return arr
            else:
                # e.g. (1, T) or (T, 1) -> (T,)
                return arr.reshape(-1)

        if include_sleep and "results" in df.columns:
            for idx_name in df.index.names:
                if idx_name is not None and idx_name not in df.columns:
                    df[idx_name] = df.index.get_level_values(idx_name)

            # Identify scalar metadata columns (non-array columns) to copy to sleep rows
            scalar_cols = [
                c
                for c in df.columns
                if not isinstance(df[c].iloc[0], (np.ndarray, list))
            ]

            sleep_rows = []
            seen_sleep_keys = set()

            for idx, row in df.iterrows():
                if row.get("phase") != "_training" and row.get("phase") != "training":
                    continue

                # Ensure sleep is added only once per (mouse_name, winMS)
                dedup_key = (row.get("mouse_name"), row.get("winMS"))
                if dedup_key in seen_sleep_keys:
                    continue

                res_obj = row["results"]
                sleep_fig = getattr(
                    res_obj, "sleepFigures", getattr(res_obj, "SleepFigures", None)
                )
                if sleep_fig is None:
                    continue

                try:
                    results_nn_phase = getattr(sleep_fig, "resultsNN_phase", None)
                    if not results_nn_phase:
                        sleep_fig.load_data()
                        results_nn_phase = getattr(sleep_fig, "resultsNN_phase", None)

                    if not isinstance(results_nn_phase, dict):
                        continue

                    seen_sleep_keys.add(dedup_key)

                    for sleep_phase_name, phase_data in results_nn_phase.items():
                        if not isinstance(phase_data, dict):
                            continue

                        raw_t = np.asarray(
                            phase_data.get(
                                name_time_column, phase_data.get("times", [])
                            )
                        )
                        t_arr = _unwrap_sleep_array(raw_t, is_2d_feature=False)
                        n_samples = len(t_arr)
                        if n_samples == 0:
                            continue

                        # Start with ONLY scalar metadata (do NOT inherit _training behavioral arrays)
                        new_row = {c: row[c] for c in scalar_cols}
                        new_row["phase"] = sleep_phase_name
                        new_row[name_time_column] = t_arr

                        # Populate arrays directly from resultsNN_phase[sleep_phase_name]
                        for col_key, val in phase_data.items():
                            if col_key == name_time_column or val is None:
                                continue
                            is_feat = col_key in (
                                "featurePred",
                                "featureTrue",
                                "fullPred",
                            )
                            arr = _unwrap_sleep_array(val, is_2d_feature=is_feat)
                            if (
                                arr is not None
                                and arr.ndim >= 1
                                and arr.shape[0] == n_samples
                            ):
                                new_row[col_key] = arr

                        # Fill core missing arrays with NaNs of matching length
                        if "featureTrue" not in new_row:
                            new_row["featureTrue"] = np.full(
                                (n_samples, n_feat_cols), np.nan
                            )
                        if "linearTrue" not in new_row:
                            new_row["linearTrue"] = np.full(n_samples, np.nan)
                        if "alignedSpeed" not in new_row:
                            new_row["alignedSpeed"] = np.full(n_samples, np.nan)

                        sleep_rows.append(new_row)

                except Exception as e:
                    warn(f"Could not load sleepFigures data for row {idx}: {e}")

            if sleep_rows:
                sleep_df = pd.DataFrame(sleep_rows)
                df = pd.concat(
                    [df.reset_index(drop=True), sleep_df],
                    ignore_index=True,
                )

                # Any array column present in behavioral rows (e.g. Shock_epoch, maxp)
                # that wasn't in sleep phase_data will be NaN (float) in sleep_df -> pad to length n_samples
                for col in df.columns:
                    if col in scalar_cols or col == name_time_column:
                        continue
                    is_array_col = (
                        df[col].apply(lambda x: isinstance(x, (np.ndarray, list))).any()
                    )
                    if is_array_col:
                        df[col] = df.apply(
                            lambda r: (
                                r[col]
                                if isinstance(r[col], (np.ndarray, list))
                                else np.full(len(r[name_time_column]), np.nan)
                            ),
                            axis=1,
                        )

        # Standardize names up front (is_fast is computed via get_mov_epochs)
        col_name_mapping = {
            "speed": "alignedSpeed",
            "time": name_time_column,
            "certainty": "predLoss",
            "linear": "linearTrue",
            "linear_hat": "linearPred",
            "bayes_linear": "bayesLinPred",
        }
        cols = [col_name_mapping.get(col, col) for col in cols]
        name_time_column = col_name_mapping.get(name_time_column, name_time_column)

        assert name_time_column in df.columns, (
            f"Time column '{name_time_column}' is not present in the DataFrame."
        )

        restrict_targets = [
            "breathing_rate",
            "breathing_power",
            "lfp_bulb",
            "heart_rate",
        ]
        restrict_cols_present = [c for c in cols if c in restrict_targets]
        need_to_restrict = len(restrict_cols_present) > 0

        which_restrictor = next((c for c in cols if c in restrict_targets), None)

        # 1. Configuration Mappings
        if n_feat_cols == 4:
            true_mapping = {"x": 0, "y": 1, "head_dir": 2, "thigmo": 3}
            pred_mapping = {"x_hat": 0, "y_hat": 1, "head_dir_hat": 2, "thigmo_hat": 3}
            bayes_pred_mapping = {
                "bayes_x": 0,
                "bayes_y": 1,
                "bayes_head_dir_hat": 2,
            }
        elif n_feat_cols == 3:
            for c_rem in ("thigmo", "thigmo_hat"):
                if c_rem in cols:
                    cols.remove(c_rem)
            true_mapping = {"x": 0, "y": 1, "head_dir": 2}
            pred_mapping = {"x_hat": 0, "y_hat": 1, "head_dir_hat": 2}
            bayes_pred_mapping = {
                "bayes_x": 0,
                "bayes_y": 1,
                "bayes_head_dir_hat": 2,
            }

        epoch_configs = {
            "is_fast": {
                "fetch_method": "get_mov_epochs",
                "attr_name": "mov_epochs",
            },
            "is_ripples": {
                "fetch_method": "get_ripples_epochs",
                "attr_name": "ripples_epochs",
            },
            "is_freezing": {
                "fetch_method": "get_freeze_epochs",
                "attr_name": "freeze_epochs",
            },
            "is_slow_freezing": {
                "fetch_method": "get_slow_breathing_freeze_epochs",
                "attr_name": "slow_freeze_epochs",
            },
            "is_fast_freezing": {
                "fetch_method": "get_fast_breathing_freeze_epochs",
                "attr_name": "fast_freeze_epochs",
            },
            "is_stim": {
                "fetch_method": "get_stim_epochs",
                "attr_name": "stim_epochs",
            },
            "is_sws": {
                "fetch_method": "get_sws_epochs",
                "attr_name": "sws_epochs",
            },
            "is_rem": {
                "fetch_method": "get_rem_epochs",
                "attr_name": "rem_epochs",
            },
            "is_wake_in_sleep": {
                "fetch_method": "get_sleep_wake_epochs",
                "attr_name": "wake_epochs_in_sleep",
            },
            "is_microwake": {
                "fetch_method": "get_micro_wake_epochs",
                "attr_name": "microwake_epochs",
            },
            "is_spindle": {
                "fetch_method": "get_spindle_epochs",
                "attr_name": "spindle_epochs",
            },
            "is_delta": {
                "fetch_method": "get_delta_epochs",
                "attr_name": "delta_epochs",
            },
        }

        # 2. Preprocess Metadata, Index levels, and Custom Mask Arrays
        for col in cols:
            if col in true_mapping or col in pred_mapping or col in bayes_pred_mapping:
                continue
            if col in df.index.names and col not in df.columns:
                df[col] = df.index.get_level_values(col)
            if col in epoch_configs and (col not in df.columns or df[col].isna().any()):
                cfg = epoch_configs[col]
                print(
                    f"Computing epoch mask for '{col}' using {cfg['fetch_method']} and {cfg['attr_name']}..."
                )
                df[col] = self._compute_epoch_mask(
                    df, col, cfg["fetch_method"], cfg["attr_name"]
                )
            if col not in df.columns:
                raise ValueError(f"Requested column '{col}' not found in DataFrame.")
            if col == "phase":
                next_phase_id = max(PHASE_MAPPING.values()) + 1
                dynamic_map = dict(PHASE_MAPPING)
                for p in df[col].unique():
                    if p not in dynamic_map:
                        dynamic_map[p] = next_phase_id
                        next_phase_id += 1
                df[col] = df[col].map(dynamic_map).astype(int)
                # also give the Str name of the phase in a new column
                df["phase_name"] = df[col].map({v: k for k, v in dynamic_map.items()})
                if "phase_name" not in cols:
                    cols.append("phase_name")

            if col == "mouse":
                df[col] = df[col].astype(int)

        if need_to_restrict:
            array_cols = [
                c
                for c in df.columns
                if isinstance(df[c].iloc[0], (np.ndarray, list)) and c in cols
            ]

            array_cols.append(name_time_column)
            array_cols.append(which_restrictor)
            if any(c in true_mapping for c in cols):
                array_cols.append("featureTrue")
            if any(c in pred_mapping for c in cols):
                array_cols.append("featurePred")
            if any(c in bayes_pred_mapping for c in cols):
                array_cols.append("bayesPred")

            array_cols = list(set(array_cols))

            def align_row_time_series(row):
                times = np.asarray(row[name_time_column]).squeeze()
                time_ts = Ts(t=times)

                target_tsd = row[which_restrictor].restrict(time_ts.time_support)
                expected_len = len(target_tsd.values)

                # --- CASE 1: EMPTY TIME SUPPORT FOR THIS PHASE ---
                if expected_len == 0:
                    fallback_len = len(times)
                    for c in array_cols:
                        if c in cols or c == which_restrictor:
                            val = row[c]
                            if isinstance(val, (int, float, str)) or (
                                hasattr(val, "__len__")
                                and len(val) == 1
                                and not isinstance(val, (np.ndarray, list))
                            ):
                                continue

                            if isinstance(val, np.ndarray) and len(val.shape) > 1:
                                row[c] = [np.full((fallback_len, val.shape[1]), np.nan)]
                            else:
                                row[c] = [np.full(fallback_len, np.nan)]
                    return row

                for c in array_cols:
                    if c == which_restrictor:
                        row[c] = [target_tsd.values]
                        continue

                    val = np.array(row[c])

                    if val.ndim == 0 or val.shape[0] != len(times):
                        row[c] = [np.full(expected_len, np.nan)]
                        continue

                    if len(val.shape) == 1 or val.shape[1] <= 1:
                        source_tsd = Tsd(t=times, d=val.squeeze())
                        row[c] = [target_tsd.value_from(source_tsd).values]
                    else:
                        source_tsd = TsdFrame(t=times, d=val)
                        row[c] = [target_tsd.value_from(source_tsd).values]

                return row

            df[array_cols] = df[array_cols].apply(align_row_time_series, axis=1)

            for c in array_cols:
                df[c] = df[c].apply(lambda x: x[0] if isinstance(x, list) else x)

            print("Time alignment complete.")

        # 4. Establish accurate tracking for final array lengths
        if "featurePred" in df.columns:
            lengths = [len(x) for x in df["featurePred"]]
        elif "featureTrue" in df.columns:
            lengths = [len(x) for x in df["featureTrue"]]
        elif need_to_restrict:
            lengths = [len(x) for x in df[which_restrictor]]
        else:
            raise ValueError("Cannot determine time-series lengths securely.")

        # 5. Extract and Construct long-form Matrix arrays
        true_matrix = None
        pred_matrix = None
        extracted_data = {}

        for col in cols:
            if col in true_mapping:
                if true_matrix is None:
                    true_matrix = np.concatenate(df["featureTrue"].values, axis=0)
                idx = true_mapping[col]
                extracted_data[col] = true_matrix[:, idx]

            elif col in pred_mapping:
                if pred_matrix is None:
                    pred_matrix = np.concatenate(df["featurePred"].values, axis=0)
                idx = pred_mapping[col]
                extracted_data[col] = pred_matrix[:, idx]

            elif col in bayes_pred_mapping:
                if pred_matrix is None:
                    pred_matrix = np.concatenate(df["bayesPred"].values, axis=0)
                idx = bayes_pred_mapping[col]
                extracted_data[col] = pred_matrix[:, idx]

            elif col in df.columns:
                first_val = df[col].iloc[0]
                if isinstance(first_val, (np.ndarray, list)):
                    extracted_data[col] = np.concatenate(
                        [np.asarray(x).squeeze() for x in df[col].values]
                    )
                else:
                    extracted_data[col] = np.repeat(df[col].values, lengths)
            else:
                raise KeyError(f"Column '{col}' not found in configuration layouts.")

        # 6. Revert standardized names back to their requested external aliases
        inverted_mapping = {v: k for k, v in col_name_mapping.items()}
        clean_df = pd.DataFrame(extracted_data)
        clean_df.rename(columns=inverted_mapping, inplace=True)

        for col in clean_df.columns:
            if (
                col.startswith("is")
                and len(np.unique(clean_df[col].dropna().values)) <= 2
            ):
                clean_df[col] = clean_df[col].fillna(False).astype(bool)

        # ZoneEpoch mapping
        if all([col in clean_df.columns for col in EPOCH_MAPPING.keys()]):
            epoch_cols = list(EPOCH_MAPPING.keys())
            clean_df["ZoneEpoch"] = (
                clean_df.reset_index(drop=True)[epoch_cols]
                .astype(bool)
                .idxmax(axis=1)
                .map(EPOCH_MAPPING)
            )

        # SleepStage mapping
        present_sleep_cols = [
            col for col in SLEEP_STAGE_MAPPING.keys() if col in clean_df.columns
        ]
        if present_sleep_cols:
            sleep_bool_df = clean_df.reset_index(drop=True)[present_sleep_cols].astype(
                bool
            )
            clean_df["SleepStage"] = np.where(
                sleep_bool_df.any(axis=1),
                sleep_bool_df.idxmax(axis=1).map(SLEEP_STAGE_MAPPING),
                "Undefined",
            )

        return clean_df

    def plot_1d_tuning_curves_during_events_from_clean(
        self,
        clean_df: Optional[pd.DataFrame] = None,
        feature: str = "linear",
        phase="cond",
        which: Union[str, List[str]] = "ripples",
        plot_bias: bool = False,
        path: Optional[str] = None,
        title_suffix: Optional[str] = None,
    ):
        if clean_df is None:
            clean_df = self.get_clean_df()
        else:
            clean_df = clean_df.copy()

        # we assume otherwise the dataframe is already flattened in the correct format, and subsetted for interesting manipe etc
        clean_df.reset_index(drop=False, inplace=True)

        if isinstance(which, str):
            which = [which]

        event_mask = np.zeros(len(clean_df), dtype=bool)
        if "ripples" in which:
            event_mask += clean_df["is_ripples"].astype(bool)

        if "freezing" in which:
            event_mask += clean_df["is_freezing"].astype(bool)

        if "fast" in which:
            event_mask += clean_df["is_fast"].astype(bool)

        if "stim" in which:
            event_mask += clean_df["is_stim"].astype(bool)

        event_mask = event_mask.astype(bool)
        phase_mask = clean_df["phase"] == PHASE_MAPPING[phase]

        true_feature = clean_df[feature][event_mask & phase_mask].values
        pred_feature = clean_df[f"{feature}_hat"][event_mask & phase_mask].values

        true_density, centers = get_1d_tuning_curve(
            true_feature, np.ones_like(true_feature, dtype=bool)
        )
        pred_density, _ = get_1d_tuning_curve(
            pred_feature, np.ones_like(pred_feature, dtype=bool)
        )

        if plot_bias:
            fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
            ax1, ax2 = axs
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=(10, 8))

        ax1.plot(
            centers, true_density, label=f"True Position {which}", color="black", lw=2
        )
        ax1.plot(
            centers,
            pred_density,
            label="Predicted Position",
            color="red",
            linestyle="--",
        )
        ax1.fill_between(
            centers,
            pred_density,
            alpha=0.3,
            color="red",
        )

        title = f"Spatial Representation During {which} in {phase} (n_evts = {clean_df[phase_mask & event_mask].shape[0]})."

        if title_suffix is None:
            title_suffix = f"Gathered from {clean_df[phase_mask]['mouse_name'].unique().shape[0]} PAG mice."
        title += f"\n{title_suffix}"

        ax1.set_title(title)
        ax1.set_ylabel("Normalized Density")
        ax1.legend()

        if plot_bias:
            bias = pred_density - true_density
            ax2.bar(
                centers,
                bias,
                width=(centers[1] - centers[0]),
                color="purple",
                alpha=0.7,
            )
            ax2.axhline(0, color="grey", lw=1)
            ax2.set_title(
                "Prediction Bias (Pred - True) during Freezing in Conditioning"
            )
            ax2.set_xlabel("Linearized Position (0-1)")
            ax2.set_ylabel("Bias Delta")
            ax2.legend()

        plt.tight_layout()
        if path is not None:
            plt.savefig(path)

        plt.show()

    @classmethod
    def from_dict_and_df(
        cls,
        dir: pd.DataFrame,
        mice_nb: List[int],
        mice_manipes: List[str],
        dict: dict,
        df: pd.DataFrame,
        nameExp: Optional[List[str]] = None,
        timeWindows: Optional[List[int]] = None,
        phases: Optional[List[str]] = None,
        **kwargs,
    ):
        """
        Create a Results_Loader object from a dictionary and a DataFrame.

        Args:
            dir (pd.DataFrame): PathForExperiments DataFrame with columns for folder Results, mouse names, manipes, network paths, etc.
            mice_nb (List[int]): List of mouse numbers to filter results.
            dict (dict): Dictionary containing the results.
            df (pd.DataFrame): DataFrame containing the results.
            timeWindows (List[int]): List of time windows in milliseconds to filter results. If None, uses all available windows.

        Returns:
            Results_Loader: A new Results_Loader object.
        """
        return cls(
            dir=dir,
            mice_nb=mice_nb,
            mice_manipes=mice_manipes,
            dict=dict,
            df=df,
            timeWindows=timeWindows,
            nameExp=nameExp,
            phases=phases,
            **kwargs,
        )

    def mean_error_matrix_linerrors_by_speed_new(
        self,
        nbins=40,
        save=True,
        folder=None,
        show=False,
        nameExp_list=None,
        phase_list=None,
        winMS_list=None,
        removeMice_list=None,
    ):
        import cmcrameri.cm as cmc

        folder = folder or getattr(self, "folderFigures", None)
        used_df = self.results_df.copy()

        if removeMice_list is not None:
            if not isinstance(removeMice_list, list):
                removeMice_list = [removeMice_list]
            used_df = used_df.query("mouse_name not in @removeMice_list")

        grouped = used_df.groupby(["nameExp", "phase", "winMS"])

        # --- [Filtering Logic] ---
        if nameExp_list is not None:
            if not isinstance(nameExp_list, list):
                nameExp_list = [nameExp_list]
            grouped = grouped.filter(lambda x: x.name[0] in nameExp_list).groupby(
                ["nameExp", "phase", "winMS"]
            )
        if phase_list is not None:
            if not isinstance(phase_list, list):
                phase_list = [phase_list]
            grouped = grouped.filter(lambda x: x.name[1] in phase_list).groupby(
                ["nameExp", "phase", "winMS"]
            )
        if winMS_list is not None:
            if not isinstance(winMS_list, list):
                winMS_list = [winMS_list]
            winMS_list = [int(w) for w in winMS_list]
            grouped = grouped.filter(lambda x: int(x.name[2]) in winMS_list).groupby(
                ["nameExp", "phase", "winMS"]
            )

        # ---------------------------------------------------------------------
        # PASS 1: Extract data and determine the GLOBAL minimum sample size
        # ---------------------------------------------------------------------
        global_min_samples = float("inf")
        processed_groups = {}

        for (nameExp, phase, winMS), df in grouped:
            df = df.reset_index(drop=False)

            linPred_fast_list, linTrue_fast_list = [], []
            linPred_slow_list, linTrue_slow_list = [], []

            for _, row in df.iterrows():
                speed_mask = row["speedMask"]
                epochMask = np.ones_like(row["timeNN"], dtype=bool)

                # Fast
                mask_fast = speed_mask & epochMask
                linPred_fast_list.append(row["linearPred"][mask_fast])
                linTrue_fast_list.append(row["linearTrue"][mask_fast])

                # Slow
                mask_slow = ~speed_mask & epochMask
                linPred_slow_list.append(row["linearPred"][mask_slow])
                linTrue_slow_list.append(row["linearTrue"][mask_slow])

            # Flatten row-wise outputs into continuous arrays
            fast_pred = (
                np.concatenate(linPred_fast_list).reshape(-1)
                if linPred_fast_list
                else np.array([])
            )
            fast_true = (
                np.concatenate(linTrue_fast_list).reshape(-1)
                if linTrue_fast_list
                else np.array([])
            )

            slow_pred = (
                np.concatenate(linPred_slow_list).reshape(-1)
                if linPred_slow_list
                else np.array([])
            )
            slow_true = (
                np.concatenate(linTrue_slow_list).reshape(-1)
                if linTrue_slow_list
                else np.array([])
            )

            n_fast = len(fast_pred)
            n_slow = len(slow_pred)

            # Update our global minimum threshold with non-empty groups
            if n_fast > 0:
                global_min_samples = min(global_min_samples, n_fast)
            if n_slow > 0:
                global_min_samples = min(global_min_samples, n_slow)

            # Cache raw data subsets in memory to avoid repetitive parsing
            processed_groups[(nameExp, phase, winMS)] = {
                "fast_pred": fast_pred,
                "fast_true": fast_true,
                "slow_pred": slow_pred,
                "slow_true": slow_true,
            }

        # If no valid data points were found anywhere, terminate early
        if global_min_samples == float("inf") or global_min_samples == 0:
            print("Warning: No valid data found to compute matrices.")
            return

        print(
            f"Global matching enabled. Undersampling all conditions to: {global_min_samples} points."
        )

        # ---------------------------------------------------------------------
        # PASS 2: Apply global undersampling, build matrices, and calculate global vmax
        # ---------------------------------------------------------------------
        all_matrices = []
        global_vmax = 0.0
        rng = np.random.default_rng(
            seed=42
        )  # Structured random state for reproducibility

        for (nameExp, phase, winMS), data in processed_groups.items():
            fast_pred, fast_true = data["fast_pred"], data["fast_true"]
            slow_pred, slow_true = data["slow_pred"], data["slow_true"]

            # Undersample Fast
            if len(fast_pred) >= global_min_samples:
                idx_fast = rng.choice(
                    len(fast_pred), size=global_min_samples, replace=False
                )
                fast_pred = fast_pred[idx_fast]
                fast_true = fast_true[idx_fast]

            # Undersample Slow
            if len(slow_pred) >= global_min_samples:
                idx_slow = rng.choice(
                    len(slow_pred), size=global_min_samples, replace=False
                )
                slow_pred = slow_pred[idx_slow]
                slow_true = slow_true[idx_slow]

            # Compute Histograms
            H_fast, H_slow, xedges, yedges = None, None, None, None

            if len(fast_pred) > 0:
                H_fast, xedges, yedges = np.histogram2d(
                    fast_pred,
                    fast_true,
                    bins=(nbins, nbins),
                    range=[[0, 1], [0, 1]],
                )
                with np.errstate(invalid="ignore"):
                    row_sums = H_fast.sum(axis=1, keepdims=True)
                    H_fast = np.where(row_sums > 0, H_fast / row_sums, 0)
                global_vmax = max(global_vmax, H_fast.max())

            if len(slow_pred) > 0:
                H_slow, xedges, yedges = np.histogram2d(
                    slow_pred,
                    slow_true,
                    bins=(nbins, nbins),
                    range=[[0, 1], [0, 1]],
                )
                with np.errstate(invalid="ignore"):
                    row_sums = H_slow.sum(axis=1, keepdims=True)
                    H_slow = np.where(row_sums > 0, H_slow / row_sums, 0)
                global_vmax = max(global_vmax, H_slow.max())

            if H_fast is not None or H_slow is not None:
                extent = (
                    [xedges[0], xedges[-1], yedges[0], yedges[-1]]
                    if xedges is not None
                    else [0, 1, 0, 1]
                )
                all_matrices.append(
                    {
                        "metadata": (nameExp, phase, winMS),
                        "H_fast": H_fast,
                        "H_slow": H_slow,
                        "extent": extent,
                    }
                )

        # Fallback value if all computed arrays turned out empty
        if global_vmax == 0:
            global_vmax = 1.0

        # ---------------------------------------------------------------------
        # PASS 3: Plot everything with a shared dynamic global scale
        # ---------------------------------------------------------------------
        for item in all_matrices:
            nameExp, phase, winMS = item["metadata"]
            extent = item["extent"]

            fig, axes = plt.subplots(
                ncols=2, nrows=1, figsize=(11, 5), sharex=True, sharey=True
            )

            # Plot Fast Speeds
            ax_fast = axes[0]
            ax_fast.set_xlim(0, 1)
            ax_fast.set_ylim(0, 1)
            if item["H_fast"] is not None:
                im_fast = ax_fast.imshow(
                    item["H_fast"].T,
                    extent=extent,
                    cmap=cmc.batlow,
                    vmin=0,
                    vmax=global_vmax,  # Scale matches globally across all plots
                    interpolation="none",
                    origin="lower",
                    aspect="auto",
                )
                fig.colorbar(im_fast, ax=ax_fast)
            ax_fast.set_title("Fast speeds only")

            # Plot Slow Speeds
            ax_slow = axes[1]
            ax_slow.set_xlim(0, 1)
            ax_slow.set_ylim(0, 1)
            if item["H_slow"] is not None:
                im_slow = ax_slow.imshow(
                    item["H_slow"].T,
                    extent=extent,
                    cmap=cmc.batlow,
                    vmin=0,
                    vmax=global_vmax,  # Scale matches globally across all plots
                    interpolation="none",
                    origin="lower",
                    aspect="auto",
                )
                fig.colorbar(im_slow, ax=ax_slow)
            ax_slow.set_title("Slow speeds only")

            fig.suptitle(
                f"{nameExp} | Phase: {phase} | winMS: {winMS} (N={global_min_samples})"
            )
            fig.text(0.5, 0.04, "Predicted linPos", ha="center")
            fig.text(0.04, 0.5, "True linPos", va="center", rotation="vertical")
            fig.tight_layout(rect=[0.05, 0.05, 0.95, 0.9])

            if save and folder is not None:
                fname = (
                    f"errorMatrix_{nameExp}_phase{phase}_win{winMS}_globalMatch_batlow"
                )
                fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
                fig.savefig(os.path.join(folder, fname + ".svg"))

            if show:
                plt.show()
            plt.close(fig)

    def mean_error_matrix_linerrors_by_speed(
        self,
        nbins=40,
        save=True,
        folder=None,
        show=False,
        nameExp_list=None,
        phase_list=None,
        winMS_list=None,
        removeMice_list=None,
    ):
        import cmcrameri.cm as cmc

        folder = folder or getattr(self, "folderFigures", None)
        used_df = self.results_df.copy()

        if removeMice_list is not None:
            if not isinstance(removeMice_list, list):
                removeMice_list = [removeMice_list]
            used_df = used_df.query("mouse_name not in @removeMice_list")

        grouped = used_df.groupby(["nameExp", "phase", "winMS"])

        # --- [Filtering Logic remains the same as your original code] ---
        if nameExp_list is not None:
            if not isinstance(nameExp_list, list):
                nameExp_list = [nameExp_list]
            grouped = grouped.filter(lambda x: x.name[0] in nameExp_list).groupby(
                ["nameExp", "phase", "winMS"]
            )
        if phase_list is not None:
            if not isinstance(phase_list, list):
                phase_list = [phase_list]
            grouped = grouped.filter(lambda x: x.name[1] in phase_list).groupby(
                ["nameExp", "phase", "winMS"]
            )
        if winMS_list is not None:
            if not isinstance(winMS_list, list):
                winMS_list = [winMS_list]
            winMS_list = [int(w) for w in winMS_list]
            grouped = grouped.filter(lambda x: int(x.name[2]) in winMS_list).groupby(
                ["nameExp", "phase", "winMS"]
            )

        # ---------------------------------------------------------
        # PASS 1: Gather data and normalize rows locally [0, 1]
        # ---------------------------------------------------------
        all_matrices = []

        for (nameExp, phase, winMS), df in grouped:
            df = df.reset_index(drop=False)

            linPred_fast, linTrue_fast = [], []
            linPred_slow, linTrue_slow = [], []

            for _, row in df.iterrows():
                row["mouse_name"]
                speed_mask = row["speedMask"]
                epochMask = np.ones_like(row["timeNN"], dtype=bool)

                # Fast
                mask_fast = speed_mask & epochMask
                linPred_fast.append(row["linearPred"][mask_fast])
                linTrue_fast.append(row["linearTrue"][mask_fast])

                # Slow
                mask_slow = ~speed_mask & epochMask
                linPred_slow.append(row["linearPred"][mask_slow])
                linTrue_slow.append(row["linearTrue"][mask_slow])

            # Compute Histograms
            H_fast, H_slow, xedges, yedges = None, None, None, None

            if linPred_fast:
                # Note: We use density=False here because we will manually normalize rows by counts
                H_fast, xedges, yedges = np.histogram2d(
                    np.concatenate(linPred_fast).reshape(-1),
                    np.concatenate(linTrue_fast).reshape(-1),
                    bins=(nbins, nbins),
                    range=[[0, 1], [0, 1]],
                )
                # Local Row-wise Normalization (Maximum of each true position row becomes 1.0)
                # with np.errstate(invalid="ignore"):
                #     row_maxs = H_fast.max(axis=1, keepdims=True)
                #     H_fast = np.where(row_maxs > 0, H_fast / row_maxs, 0)
                # Normalize by row SUM instead of row MAX
                with np.errstate(invalid="ignore"):
                    row_sums = H_fast.sum(axis=1, keepdims=True)
                    H_fast = np.where(row_sums > 0, H_fast / row_sums, 0)

            if linPred_slow:
                H_slow, xedges, yedges = np.histogram2d(
                    np.concatenate(linPred_slow).reshape(-1),
                    np.concatenate(linTrue_slow).reshape(-1),
                    bins=(nbins, nbins),
                    range=[[0, 1], [0, 1]],
                )
                # # Local Row-wise Normalization
                # with np.errstate(invalid="ignore"):
                #     row_maxs = H_slow.max(axis=1, keepdims=True)
                #     H_slow = np.where(row_maxs > 0, H_slow / row_maxs, 0)
                #
                with np.errstate(invalid="ignore"):
                    row_sums = H_slow.sum(axis=1, keepdims=True)
                    H_slow = np.where(row_sums > 0, H_slow / row_sums, 0)

            if H_fast is not None or H_slow is not None:
                extent = (
                    [xedges[0], xedges[-1], yedges[0], yedges[-1]]
                    if xedges is not None
                    else [0, 1, 0, 1]
                )
                all_matrices.append(
                    {
                        "metadata": (nameExp, phase, winMS),
                        "H_fast": H_fast,
                        "H_slow": H_slow,
                        "extent": extent,
                    }
                )

        # ---------------------------------------------------------
        # PASS 2: Plot everything with a forced absolute limit of [0, 1]
        # ---------------------------------------------------------
        for item in all_matrices:
            nameExp, phase, winMS = item["metadata"]
            extent = item["extent"]

            fig, axes = plt.subplots(
                ncols=2, nrows=1, figsize=(11, 5), sharex=True, sharey=True
            )

            # Plot Fast Speeds
            ax_fast = axes[0]
            ax_fast.set_xlim(0, 1)
            ax_fast.set_ylim(0, 1)
            if item["H_fast"] is not None:
                im_fast = ax_fast.imshow(
                    item["H_fast"].T,
                    extent=extent,
                    cmap=cmc.batlow,
                    vmin=0,
                    vmax=1.0,  # Scale is now strictly 0 to 1 across ALL phases
                    interpolation="none",
                    origin="lower",
                    aspect="auto",
                )
                fig.colorbar(im_fast, ax=ax_fast)
            ax_fast.set_title("Fast speeds only")

            # Plot Slow Speeds
            ax_slow = axes[1]
            ax_slow.set_xlim(0, 1)
            ax_slow.set_ylim(0, 1)
            if item["H_slow"] is not None:
                im_slow = ax_slow.imshow(
                    item["H_slow"].T,
                    extent=extent,
                    cmap=cmc.batlow,
                    vmin=0,
                    vmax=1.0,  # Scale is now strictly 0 to 1 across ALL phases
                    interpolation="none",
                    origin="lower",
                    aspect="auto",
                )
                fig.colorbar(im_slow, ax=ax_slow)
            ax_slow.set_title("Slow speeds only")

            fig.suptitle(f"{nameExp} | Phase: {phase} | winMS: {winMS}")
            fig.text(0.5, 0.04, "Predicted linPos", ha="center")
            fig.text(0.04, 0.5, "True linPos", va="center", rotation="vertical")
            fig.tight_layout(rect=[0.05, 0.05, 0.95, 0.9])

            if save and folder is not None:
                fname = f"errorMatrix_{nameExp}_phase{phase}_win{winMS}_rowNorm_batlow"
                fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
                fig.savefig(os.path.join(folder, fname + ".svg"))

            if show:
                plt.show()
            plt.close(fig)

    def correlation_entropy_maxp_vs_KL(
        self, suffixes=None, save=True, folder=None, show=False
    ):
        """
        For each (nameExp, mouse, phase, winMS), load decoding_results pkl from Mouse_Results,
        compute KL loss, and plot correlations vs entropy and maxp.

        Args:
            suffixes (list[str], optional): Suffixes to load. If None, uses self.suffixes if present.
            save (bool): Whether to save figures.
            folder (str): Folder to save into. Defaults to self.folderFigures.
        """

        folder = folder or getattr(self, "folderFigures", None)
        suffixes = suffixes or getattr(self, "suffixes", [""])
        # Try to get ANN loss layer
        from neuroencoders.fullEncoder.nnUtils import GaussianHeatmapLosses

        try:
            loss_layer = GaussianHeatmapLosses(
                **self.results_df["results"][0].ann.gaussian_layer_loss_config
            )
            logits_layer = self.results_df["results"][0].ann.GaussianHeatmap
        except Exception:
            print("Trying to load ANN trainers...")
            try:
                self.results_df["results"][0].load_trainers(which="ann")
                loss_layer = GaussianHeatmapLosses(
                    **self.results_df["results"][0].ann.gaussian_layer_loss_config
                )
                logits_layer = self.results_df["results"][0].ann.GaussianHeatmap
            except Exception as e2:
                print(f"Could not get ANN loss layer: {e2}")
                raise

        for _, row in self.results_df.iterrows():
            nameExp = row["nameExp"]
            phase = row["phase"]
            winMS = row["winMS"]
            mouse_name = row["mouse_name"]
            mouse_results = row["results"]  # <-- the Mouse_Results object

            for suffix in suffixes:
                ws = str(winMS)
                pkl_path = os.path.join(
                    mouse_results.projectPath.experimentPath,
                    "results",
                    ws,
                    f"decoding_results{suffix}.pkl",
                )
                if not os.path.exists(pkl_path):
                    print(f"Missing {pkl_path}, skipping")
                    continue

                # --- Load only this file ---
                try:
                    with open(pkl_path, "rb") as f:
                        decoding_results = pickle.load(f)
                except Exception as e:
                    print(f"Failed to load {pkl_path}: {e}")
                    continue

                # --- Compute KL loss ---
                logits_hw = decoding_results["logits_hw"]
                target_hw = decoding_results["featureTrue"][:, :2]
                target_hw = logits_layer.gaussian_heatmap_targets(target_hw).numpy()
                inputs = {"logits": logits_hw, "targets": target_hw}
                kl_loss = (
                    loss_layer(inputs["targets"], inputs["logits"]).numpy().flatten()
                )

                entropy = decoding_results["Hn"].flatten()
                max_proba = decoding_results["maxp"].flatten()
                times = decoding_results["times"].flatten()

                # --- Plot correlations ---
                fig, axs = plt.subplots(2, 2, figsize=(12, 10))

                # KL vs Entropy
                sc = axs[0, 0].scatter(entropy, kl_loss, c=times, cmap="viridis", s=5)
                axs[0, 0].set_xlabel("Entropy")
                axs[0, 0].set_ylabel("KL Loss")
                axs[0, 0].set_title("KL Loss vs Entropy")
                plt.colorbar(sc, ax=axs[0, 0], label="Time")
                if len(entropy) > 2:
                    p = np.polyfit(entropy, kl_loss, 2)
                    x_fit = np.linspace(entropy.min(), entropy.max(), 100)
                    axs[0, 0].plot(x_fit, np.polyval(p, x_fit), "r-", label="Poly2 fit")
                    axs[0, 0].legend()

                # KL vs Max Proba
                sc = axs[0, 1].scatter(max_proba, kl_loss, c=times, cmap="viridis", s=5)
                axs[0, 1].set_xlabel("Max Proba")
                axs[0, 1].set_ylabel("KL Loss")
                axs[0, 1].set_title("KL Loss vs Max Proba")
                plt.colorbar(sc, ax=axs[0, 1], label="Time")
                if len(max_proba) > 2:
                    p = np.polyfit(max_proba, kl_loss, 2)
                    x_fit = np.linspace(max_proba.min(), max_proba.max(), 100)
                    axs[0, 1].plot(x_fit, np.polyval(p, x_fit), "r-", label="Poly2 fit")
                    axs[0, 1].legend()

                # KL vs Time
                axs[1, 0].plot(times, kl_loss, "k.", markersize=3, alpha=0.5)
                axs[1, 0].set_xlabel("Time")
                axs[1, 0].set_ylabel("KL Loss")
                axs[1, 0].set_title("KL Loss over Time")

                # KL vs Entropy/MaxP ratio
                ratio = entropy / (max_proba + 1e-9)
                sc = axs[1, 1].scatter(ratio, kl_loss, c=times, cmap="viridis", s=5)
                axs[1, 1].set_xlabel("Entropy / MaxP")
                axs[1, 1].set_ylabel("KL Loss")
                axs[1, 1].set_title("KL Loss vs Entropy/MaxP")
                plt.colorbar(sc, ax=axs[1, 1], label="Time")

                fig.suptitle(
                    f"{nameExp} | Mouse: {mouse_name} | Phase: {phase} | winMS: {winMS} | {suffix}",
                    y=1.02,
                )
                fig.tight_layout(rect=[0.05, 0.05, 0.95, 0.92])

                if save and folder is not None:
                    fname = (
                        f"klCorr_{nameExp}_{mouse_name}_phase{phase}_win{winMS}{suffix}"
                    )
                    fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
                    fig.savefig(os.path.join(folder, fname + ".svg"))
                if show:
                    plt.show()
                plt.close(fig)

                # cleanup
                del decoding_results

    def pooled_correlation_entropy_maxp_vs_KL(
        self,
        suffixes=None,
        against="entropy",
        z_var_cmap="times",
        save=True,
        folder=None,
        show=False,
    ):
        """
        For each suffix:
          - Select rows with phase == f"_{suffix}"
          - Group by (nameExp, phase, winMS)
          - Load decoding_results.pkl for each row
          - Compute pooled correlations vs entropy/maxp
          - Plot + save one figure per suffix
        """

        folder = folder or getattr(self, "folderFigures", None)
        suffixes = suffixes or getattr(self, "suffixes", [""])

        # --- Try to get ANN loss layer once ---
        from neuroencoders.fullEncoder.nnUtils import GaussianHeatmapLosses

        try:
            loss_layer = GaussianHeatmapLosses(
                **self.results_df["results"][0].ann.gaussian_layer_loss_config
            )
            logits_layer = self.results_df["results"][0].ann.GaussianHeatmap
        except Exception:
            print("Trying to load ANN trainers...")
            self.results_df["results"][0].load_trainers(which="ann")
            loss_layer = GaussianHeatmapLosses(
                **self.results_df["results"][0].ann.gaussian_layer_loss_config
            )
            logits_layer = self.results_df["results"][0].ann.GaussianHeatmap

        # --- loop over suffixes ---
        for suffix in suffixes:
            suffix_tag = suffix.strip("_")
            print(f"\nProcessing suffix: {suffix} (tag: {suffix_tag})")
            grouped = self.results_df.query("phase == @suffix_tag").groupby(
                ["nameExp", "phase", "winMS"]
            )
            for (nameExp, phase, winMS), df in grouped:
                all_entropy, all_maxp, all_times, all_kl = [], [], [], []
                fast_entropy, fast_maxp, fast_times, fast_kl = [], [], [], []
                z_var, fast_z_var = [], []
                if phase != suffix_tag:
                    continue  # only keep rows for this suffix

                for _, row in df.iterrows():
                    mouse_results = row["results"]

                    ws = str(winMS)
                    pkl_path = os.path.join(
                        mouse_results.projectPath.experimentPath,
                        "results",
                        ws,
                        f"decoding_results{suffix}.pkl",
                    )
                    if not os.path.exists(pkl_path):
                        continue

                    try:
                        with open(pkl_path, "rb") as f:
                            decoding_results = pickle.load(f)
                    except Exception as e:
                        print(f"Failed to load {pkl_path}: {e}")
                        continue

                    # --- compute KL loss ---
                    logits_hw = decoding_results["logits_hw"]
                    target_hw = decoding_results["featureTrue"][:, :2]
                    target_hw = logits_layer.gaussian_heatmap_targets(target_hw).numpy()
                    inputs = {"logits": logits_hw, "targets": target_hw}
                    kl_loss = (
                        loss_layer(inputs["targets"], inputs["logits"])
                        .numpy()
                        .flatten()
                    )

                    entropy = decoding_results["Hn"].flatten()
                    max_proba = decoding_results["maxp"].flatten()
                    times = decoding_results["times"].flatten()

                    # append pooled
                    all_entropy.append(entropy)
                    all_maxp.append(max_proba)
                    all_times.append(times)
                    all_kl.append(kl_loss)
                    mask = row["speedMask"]
                    fast_entropy.append(entropy[mask])
                    fast_maxp.append(max_proba[mask])
                    fast_times.append(times[mask])
                    fast_kl.append(kl_loss[mask])
                    if z_var_cmap == "mouse":
                        z_var.append(
                            np.repeat(
                                f"{row['nameExp']}_{row['mouse_name']}",
                                len(entropy),
                            )
                        )
                        fast_z_var.append(
                            np.repeat(
                                f"{row['nameExp']}_{row['mouse_name']}",
                                np.sum(mask),
                            )
                        )
                    else:
                        pass  # z_var = all_times

                    # cleanup
                    del decoding_results

                # --- skip if no data ---
                if not all_kl:
                    print(
                        f"No valid data for suffix {suffix}, nameExp {nameExp}, phase {phase}, winMS {winMS}"
                    )
                    continue

                # --- concatenate pooled data ---
                all_entropy = np.concatenate(all_entropy).reshape(-1)
                all_maxp = np.concatenate(all_maxp).reshape(-1)
                all_times = np.concatenate(all_times).reshape(-1)
                all_kl = np.concatenate(all_kl).reshape(-1)
                fast_entropy = np.concatenate(fast_entropy).reshape(-1)
                fast_maxp = np.concatenate(fast_maxp).reshape(-1)
                fast_times = np.concatenate(fast_times).reshape(-1)
                fast_kl = np.concatenate(fast_kl).reshape(-1)

                length_entropy = len(all_entropy)
                to_plot = min(5000, length_entropy)
                ratio_to_plot = max(1, length_entropy // to_plot)
                print(f"Plotting {to_plot} points (1 every {ratio_to_plot})")

                length_entropy_fast = len(fast_entropy)
                to_plot = min(5000, length_entropy_fast)
                ratio_to_plot_fast = max(1, length_entropy_fast // to_plot)
                if z_var_cmap == "mouse":
                    z_var = np.concatenate(z_var).reshape(-1)
                    # create a color map for each mouse (unique value in z_var)
                    unique_mice = np.unique(z_var)
                    colors = plt.cm.get_cmap("tab20", len(unique_mice))
                    color_dict = {m: colors(i) for i, m in enumerate(unique_mice)}
                    z_var = np.array([color_dict[m] for m in z_var])
                    scatter_kwargs = {"c": z_var[::ratio_to_plot], "s": 5}
                    # same for fast
                    fast_z_var = np.concatenate(fast_z_var).reshape(-1)
                    fast_z_var = np.array([color_dict[m] for m in fast_z_var])
                    fast_scatter_kwargs = {
                        "c": fast_z_var[::ratio_to_plot_fast],
                        "s": 5,
                    }
                else:
                    z_var = all_times
                    fast_z_var = fast_times
                    scatter_kwargs = {
                        "c": z_var[::ratio_to_plot],
                        "cmap": "viridis",
                        "s": 5,
                    }
                    fast_scatter_kwargs = {
                        "c": fast_z_var[::ratio_to_plot_fast],
                        "cmap": "viridis",
                        "s": 5,
                    }

                ratio = all_entropy / (all_maxp + 1e-9)

                # --- correlations ---
                print(f"\n===== Correlations for suffix {suffix} =====")
                for name, x in {
                    "Entropy": all_entropy,
                    "Max Proba": all_maxp,
                    "Entropy/MaxP": ratio,
                }.items():
                    pear_r, pear_p = pearsonr(x, all_kl)
                    spear_r, spear_p = spearmanr(x, all_kl)
                    print(
                        f"{name:12s} vs KL Loss : "
                        f"Pearson r={pear_r:.3f} (p={pear_p:.1e}), "
                        f"Spearman r={spear_r:.3f} (p={spear_p:.1e})"
                    )

                # --- make figure ---
                fig, axs = plt.subplots(2, 2, figsize=(12, 10))

                # KL vs Entropy
                if against == "entropy":
                    var_to_show = all_entropy
                    var_to_show_fast = fast_entropy
                elif against == "maxp":
                    var_to_show = all_maxp
                    var_to_show_fast = fast_maxp
                else:
                    raise ValueError("against must be 'entropy' or 'maxp'")

                sc = axs[0, 0].scatter(
                    var_to_show[::ratio_to_plot],
                    all_kl[::ratio_to_plot],
                    **scatter_kwargs,
                )

                axs[0, 0].set_xlabel(against.capitalize())
                axs[0, 0].set_ylabel("KL Loss")
                axs[0, 0].set_title(f"KL Loss vs {against.capitalize()}")
                plt.colorbar(sc, ax=axs[0, 0], label=z_var_cmap.capitalize())

                if len(var_to_show) > 2:
                    p = np.polyfit(var_to_show, all_kl, 2)
                    x_fit = np.linspace(var_to_show.min(), var_to_show.max(), 200)
                    axs[0, 0].plot(x_fit, np.polyval(p, x_fit), "r-", label="Poly2 fit")
                    axs[0, 0].legend()

                # Same but for fast
                sc = axs[0, 1].scatter(
                    var_to_show_fast[::ratio_to_plot_fast],
                    fast_kl[::ratio_to_plot_fast],
                    **fast_scatter_kwargs,
                )
                axs[0, 1].set_xlabel(f"Fast {against.capitalize()}")
                axs[0, 1].set_ylabel("KL Loss")
                axs[0, 1].set_title(f"Fast Epochs - KL Loss vs {against.capitalize()}")
                plt.colorbar(sc, ax=axs[0, 1], label=z_var_cmap.capitalize())

                if len(var_to_show_fast) > 2:
                    p = np.polyfit(var_to_show_fast, fast_kl, 2)
                    x_fit = np.linspace(
                        var_to_show_fast.min(), var_to_show_fast.max(), 200
                    )
                    axs[0, 1].plot(x_fit, np.polyval(p, x_fit), "r-", label="Poly2 fit")
                    axs[0, 1].legend()

                # KL vs Time
                axs[1, 0].plot(
                    all_times[::ratio_to_plot],
                    all_kl[::ratio_to_plot],
                    "k.",
                    markersize=2,
                    alpha=0.5,
                )
                axs[1, 0].set_xlabel("Time")
                axs[1, 0].set_ylabel("KL Loss")
                axs[1, 0].set_title("KL Loss over Time")

                # KL vs Entropy/MaxP ratio
                sc = axs[1, 1].scatter(ratio, all_kl, c=all_times, cmap="viridis", s=5)
                axs[1, 1].set_xlabel("Entropy / MaxP")
                axs[1, 1].set_ylabel("KL Loss")
                axs[1, 1].set_title("KL Loss vs Entropy/MaxP")
                plt.colorbar(sc, ax=axs[1, 1], label="Time")

                fig.suptitle(f"{nameExp} | Phase: {phase} | winMS: {winMS}")
                fig.tight_layout()

                if save and folder is not None:
                    fname = f"klCorr_pooled_{nameExp}_phase{phase}_{winMS}_against_{against}_by_{z_var_cmap}"
                    fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
                    fig.savefig(os.path.join(folder, fname + ".svg"))
                if show:
                    plt.show()
                plt.close(fig)

    def plot_pooled_confidence_vs_error(
        self,
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        against="entropy",
        z_var_cmap="times",
        save=True,
        folder=None,
        show=True,
    ):
        """
        Pools cohort data directly from results_df to correlate model certainty
        (Entropy or MaxP) against actual Linear Error. Avoids heavy pickle/TF loading.
        """
        import os

        import matplotlib.pyplot as plt
        import numpy as np
        from scipy.stats import pearsonr, spearmanr

        folder = folder or getattr(self, "folderFigures", None)
        df = self.results_df.copy().reset_index()

        # --- Apply Filters ---
        if suffixes is not None:
            suffix_tags = [s.strip("_") for s in suffixes]
            df = df[df["phase"].isin(suffix_tags)]
        if nameExps is not None:
            df = df[df["nameExp"].isin(nameExps)]
        if winMS_list is not None:
            df = df[df["winMS"].isin(winMS_list)]

        grouped = df.groupby(["nameExp", "phase", "winMS"])

        for (nameExp, phase, winMS), group_df in grouped:
            print(f"\nProcessing Group: {nameExp} | Phase: {phase} | Window: {winMS}ms")

            all_entropy, all_maxp, all_times, all_error = [], [], [], []
            fast_entropy, fast_maxp, fast_times, fast_error = [], [], [], []
            z_var, fast_z_var = [], []

            for _, row in group_df.iterrows():
                # Extract metrics directly from DataFrame
                entropy = row.get("entropy")
                # Fallback to predLoss if maxp isn't explicitly named
                max_proba = row.get("maxp", row.get("predLoss"))
                times = row.get("timeNN")
                error = row.get("lin_error")
                speed_mask = row.get("speedMask")

                if entropy is None or max_proba is None or error is None:
                    continue

                # Ensure flat numpy arrays
                entropy = np.array(entropy).flatten()
                max_proba = np.array(max_proba).flatten()
                times = np.array(times).flatten()
                error = np.array(error).flatten()

                all_entropy.append(entropy)
                all_maxp.append(max_proba)
                all_times.append(times)
                all_error.append(error)

                # Process Active (Fast) Epochs
                if speed_mask is not None:
                    mask = np.array(speed_mask).flatten().astype(bool)
                    fast_entropy.append(entropy[mask])
                    fast_maxp.append(max_proba[mask])
                    fast_times.append(times[mask])
                    fast_error.append(error[mask])

                # Process categorical colormap (by mouse)
                if z_var_cmap == "mouse":
                    mouse_id = f"{nameExp}_{row['mouse_name']}"
                    z_var.append(np.repeat(mouse_id, len(entropy)))
                    if speed_mask is not None:
                        fast_z_var.append(np.repeat(mouse_id, np.sum(mask)))

            if not all_error:
                print(f"No valid data for {nameExp}, phase {phase}, winMS {winMS}")
                continue

            # --- Concatenate Pooled Data ---
            all_entropy = np.concatenate(all_entropy)
            all_maxp = np.concatenate(all_maxp)
            all_times = np.concatenate(all_times)
            all_error = np.concatenate(all_error)

            fast_entropy = (
                np.concatenate(fast_entropy) if fast_entropy else np.array([])
            )
            fast_maxp = np.concatenate(fast_maxp) if fast_maxp else np.array([])
            fast_times = np.concatenate(fast_times) if fast_times else np.array([])
            fast_error = np.concatenate(fast_error) if fast_error else np.array([])

            # --- Subsampling for Visual Clarity ---
            length_all = len(all_entropy)
            to_plot = min(5000, length_all)
            ratio = max(1, length_all // to_plot)

            length_fast = len(fast_entropy)
            to_plot_fast = min(5000, length_fast)
            ratio_fast = max(1, length_fast // to_plot_fast) if length_fast > 0 else 1

            # --- Colormap Prep ---
            if z_var_cmap == "mouse":
                z_var = np.concatenate(z_var)
                unique_mice = np.unique(z_var)
                colors = plt.cm.get_cmap("tab20", len(unique_mice))
                color_dict = {m: colors(i) for i, m in enumerate(unique_mice)}

                z_colors = np.array([color_dict[m] for m in z_var])
                scatter_kwargs = {"c": z_colors[::ratio], "s": 5}

                if length_fast > 0:
                    fast_z_var = np.concatenate(fast_z_var)
                    fast_z_colors = np.array([color_dict[m] for m in fast_z_var])
                    fast_scatter_kwargs = {"c": fast_z_colors[::ratio_fast], "s": 5}
            else:
                scatter_kwargs = {"c": all_times[::ratio], "cmap": "viridis", "s": 5}
                fast_scatter_kwargs = {
                    "c": fast_times[::ratio_fast],
                    "cmap": "viridis",
                    "s": 5,
                }

            ratio_metric = all_entropy / (all_maxp + 1e-9)

            # --- Statistical Correlations ---
            print(f"===== Correlations for {phase} =====")
            for name, x_vals in {
                "Entropy": all_entropy,
                "Max Proba": all_maxp,
                "Entropy/MaxP": ratio_metric,
            }.items():
                if len(x_vals) > 2:
                    pear_r, pear_p = pearsonr(x_vals, all_error)
                    spear_r, spear_p = spearmanr(x_vals, all_error)
                    print(
                        f"{name:12s} vs Linear Error: "
                        f"Pearson r={pear_r:.3f} (p={pear_p:.1e}), "
                        f"Spearman r={spear_r:.3f} (p={spear_p:.1e})"
                    )

            # --- Create Figure ---
            fig, axs = plt.subplots(2, 2, figsize=(12, 10))

            # Target variables
            if against == "entropy":
                var_to_show = all_entropy
                var_to_show_fast = fast_entropy
            elif against == "maxp":
                var_to_show = all_maxp
                var_to_show_fast = fast_maxp
            else:
                raise ValueError("against must be 'entropy' or 'maxp'")

            # 1. Metric vs Error (All Speeds)
            sc1 = axs[0, 0].scatter(
                var_to_show[::ratio], all_error[::ratio], **scatter_kwargs
            )
            axs[0, 0].set_xlabel(against.capitalize())
            axs[0, 0].set_ylabel("Linear Error (cm)")
            axs[0, 0].set_title(f"All Speeds: Error vs {against.capitalize()}")
            plt.colorbar(sc1, ax=axs[0, 0], label=z_var_cmap.capitalize())

            if len(var_to_show) > 2:
                p = np.polyfit(var_to_show, all_error, 2)
                x_fit = np.linspace(var_to_show.min(), var_to_show.max(), 200)
                axs[0, 0].plot(x_fit, np.polyval(p, x_fit), "r-", label="Poly2 fit")
                axs[0, 0].legend()

            # 2. Metric vs Error (Fast Only)
            if length_fast > 0:
                sc2 = axs[0, 1].scatter(
                    var_to_show_fast[::ratio_fast],
                    fast_error[::ratio_fast],
                    **fast_scatter_kwargs,
                )
                axs[0, 1].set_xlabel(f"Fast {against.capitalize()}")
                axs[0, 1].set_ylabel("Linear Error (cm)")
                axs[0, 1].set_title(f"Fast Epochs: Error vs {against.capitalize()}")
                plt.colorbar(sc2, ax=axs[0, 1], label=z_var_cmap.capitalize())

                if len(var_to_show_fast) > 2:
                    p_fast = np.polyfit(var_to_show_fast, fast_error, 2)
                    x_fit_fast = np.linspace(
                        var_to_show_fast.min(), var_to_show_fast.max(), 200
                    )
                    axs[0, 1].plot(
                        x_fit_fast,
                        np.polyval(p_fast, x_fit_fast),
                        "r-",
                        label="Poly2 fit",
                    )
                    axs[0, 1].legend()

            # 3. Error over Time
            axs[1, 0].plot(
                all_times[::ratio], all_error[::ratio], "k.", markersize=2, alpha=0.5
            )
            axs[1, 0].set_xlabel("Time (s)")
            axs[1, 0].set_ylabel("Linear Error (cm)")
            axs[1, 0].set_title("Error over Time")

            # 4. Error vs Entropy/MaxP Ratio
            sc4 = axs[1, 1].scatter(
                ratio_metric[::ratio], all_error[::ratio], **scatter_kwargs
            )
            axs[1, 1].set_xlabel("Entropy / MaxP")
            axs[1, 1].set_ylabel("Linear Error (cm)")
            axs[1, 1].set_title("Error vs Uncertainty Ratio")
            plt.colorbar(sc4, ax=axs[1, 1], label=z_var_cmap.capitalize())

            fig.suptitle(f"{nameExp} | Phase: {phase} | winMS: {winMS}")
            fig.tight_layout()

            if save and folder is not None:
                os.makedirs(folder, exist_ok=True)
                fname = f"pooled_error_corr_{nameExp}_phase{phase}_{winMS}_against_{against}_by_{z_var_cmap}"
                fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
                fig.savefig(os.path.join(folder, fname + ".svg"))

            if show:
                plt.show()
            plt.close(fig)

    def plot_ann_vs_bayes_linerror(
        self,
        bayes_nameExp="new_4d_GaussianHeatMap_LinearLoss_Transformer",
        error_type="selected",  # "selected" or "full"
        speed="all",  # "all", "fast", "slow"
        save=True,
        folder=None,
        show=False,
    ):
        """
        Plot ANN vs Bayesian linear errors across phases, grouped by (nameExp, winMS).
        One figure is generated per (nameExp, phase).
        Bayes results are always shown from the reference bayes_nameExp.
        Outliers are labeled with mouse IDs.

        Args:
            bayes_nameExp (str): The nameExp where Bayes results are stored.
            error_type (str): "selected" (default) or "full" to pick error metric.
            speed (str): "all" (default), "fast" (speedMask == True), "slow" (speedMask == False).
            save (bool): Save figures.
            folder (str): Output folder.
            show (bool): Show figures interactively.
        """

        df = self.results_df.copy()
        folder = folder or getattr(self, "folderFigures", None)

        # --- compute per-row mean errors from full arrays ---
        ann_errors, bayes_errors = [], []
        for _, row in df.iterrows():
            # pick which arrays to use
            ann_arr = row["lin_error"]
            bayes_arr = row["lin_error_bayes"]

            # apply speed filter if needed
            if speed != "all" and "speedMask" in row and row["speedMask"] is not None:
                mask = row["speedMask"].astype(bool)
                if speed == "fast":
                    speed_mask = mask
                elif speed == "slow":
                    speed_mask = ~mask
            else:
                speed_mask = np.ones_like(ann_arr, dtype=bool)

            if error_type == "selected":
                thresh_mask_ann = (
                    row["predLoss"] <= row["predLossThreshold"]
                )  # WARNING: we might need to change this to >= depending on how the threshold is defined
                thresh_mask_bayes = row["bayesProba"] >= row["bayesProbThreshold"]
            else:
                thresh_mask_ann = np.ones_like(ann_arr, dtype=bool)
                thresh_mask_bayes = np.ones_like(bayes_arr, dtype=bool)

            ann_arr = (
                ann_arr[thresh_mask_ann & speed_mask] if ann_arr is not None else None
            )
            bayes_arr = (
                bayes_arr[thresh_mask_bayes & speed_mask]
                if bayes_arr is not None
                else None
            )

            # compute means
            ann_mean = (
                np.nan if ann_arr is None or len(ann_arr) == 0 else np.nanmean(ann_arr)
            )
            bayes_mean = (
                np.nan
                if bayes_arr is None or len(bayes_arr) == 0
                else np.nanmean(bayes_arr)
            )

            ann_errors.append(ann_mean)
            bayes_errors.append(bayes_mean)

        df[f"{error_type}_error_ann"] = ann_errors
        df[f"{error_type}_error_bayes"] = bayes_errors

        # --- ensure Bayes results come only from bayes_nameExp ---
        df["use_bayes"] = df["nameExp"] == bayes_nameExp
        df.loc[~df["use_bayes"], f"{error_type}_error_bayes"] = np.nan
        # --- and then apply bayes results back to all nameExps --
        # --- extract Bayes gold standard ---
        bayes_df = df[df["nameExp"] == bayes_nameExp].copy()
        bayes_df = bayes_df[["mouse", "phase", "winMS", f"{error_type}_error_bayes"]]

        # rename to something neutral
        bayes_df = bayes_df.rename(columns={f"{error_type}_error_bayes": "bayes_gold"})

        # --- broadcast back to all rows ---
        df = df.merge(bayes_df, on=["mouse", "phase", "winMS"], how="left")

        # overwrite with gold everywhere
        df[f"{error_type}_error_bayes"] = df["bayes_gold"]
        df = df.drop(columns=["bayes_gold"])

        # --- loop over nameExp ---
        for nameExp in df["nameExp"].unique():
            df_exp = df[df["nameExp"] == nameExp].copy()

            for phase in df_exp["phase"].unique():
                df_phase = df_exp[df_exp["phase"] == phase].copy()
                if df_phase.empty:
                    continue

                order = sorted(df_phase["winMS"].unique(), key=lambda x: float(x))

                fig, ax = plt.subplots(figsize=(8, 10))

                # Melt for combined plotting
                long_df = pd.melt(
                    df_phase,
                    id_vars=["mouse", "winMS", "nameExp", "use_bayes"],
                    value_vars=[f"{error_type}_error_ann", f"{error_type}_error_bayes"],
                    var_name="Decoder",
                    value_name="Error",
                )
                long_df = long_df.dropna(subset=["Error"])  # Drop Bayes NaNs

                palette = {
                    f"{error_type}_error_ann": "#427590",
                    f"{error_type}_error_bayes": "#cccccc",
                }

                # Boxplots
                sns.boxplot(
                    data=long_df,
                    x="winMS",
                    y="Error",
                    hue="Decoder",
                    ax=ax,
                    order=order,
                    palette=palette,
                    showfliers=False,
                )
                # Stripplots
                sns.stripplot(
                    data=long_df,
                    x="winMS",
                    y="Error",
                    hue="Decoder",
                    dodge=True,
                    ax=ax,
                    order=order,
                    palette=palette,
                    size=7,
                    alpha=0.8,
                    edgecolor="black",
                    linewidth=0.5,
                )

                # Remove duplicate legends
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[:2], ["ANN", "Bayes"], fontsize=12, loc="best")

                # --- Statistical annotation ANN vs Bayes ---
                pairs = [
                    (
                        (win, f"{error_type}_error_ann"),
                        (win, f"{error_type}_error_bayes"),
                    )
                    for win in order
                    if (long_df["winMS"] == win).any()
                ]
                annotator = Annotator(
                    ax,
                    pairs,
                    data=long_df,
                    x="winMS",
                    y="Error",
                    hue="Decoder",
                    order=order,
                )
                annotator.configure(
                    test="t-test_paired", text_format="star", loc="inside"
                )
                annotator.apply_and_annotate()

                # --- Outlier labeling ---
                for decoder_type, metric in zip(
                    ["ANN", "Bayes"],
                    [f"{error_type}_error_ann", f"{error_type}_error_bayes"],
                ):
                    color = "#427590" if decoder_type == "ANN" else "#cccccc"
                    df_metric = df_phase[["winMS", "mouse", metric]].dropna()
                    for winMS in order:
                        vals = df_metric[df_metric["winMS"] == winMS][metric].dropna()
                        if vals.empty:
                            continue
                        fliers = [
                            y for stat in boxplot_stats(vals) for y in stat["fliers"]
                        ]
                        for outlier in fliers:
                            outlier_rows = df_metric[
                                (df_metric["winMS"] == winMS)
                                & (df_metric[metric] == outlier)
                            ]
                            for _, row in outlier_rows.iterrows():
                                x = order.index(winMS)
                                sign = +1 if decoder_type == "ANN" else -1
                                ax.annotate(
                                    row["mouse"],
                                    xy=(x, row[metric]),
                                    xytext=(2 * sign, 2 * sign),
                                    textcoords="offset points",
                                    fontsize=10,
                                    color=color,
                                )

                # --- Chance levels ---
                if hasattr(self, "chance_level"):
                    for i, winMS in enumerate(order):
                        if str(winMS) in self.chance_level:
                            ax.plot(
                                [i - 0.2, i + 0.2],
                                [self.chance_level[str(winMS)]] * 2,
                                color="black",
                                linestyle="--",
                                linewidth=3,
                                label="Chance level" if i == 0 else "",
                            )

                # --- Formatting ---
                ax.set_title(
                    f"ANN vs Bayes ({error_type} error, {speed} speed) | "
                    f"Phase: {phase} | nameExp: {nameExp} | Bayes: {bayes_nameExp}"
                )
                ax.set_xlabel("Window size (ms)", fontsize=16)
                ax.set_ylabel("Linear Error (u.a.)", fontsize=16)
                ax.tick_params(axis="both", labelsize=14)

                fig.tight_layout()

                if save and folder is not None:
                    fname = f"ann_vs_bayes_linerror_{nameExp}_phase{phase}_{error_type}_{speed}"
                    fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
                    fig.savefig(os.path.join(folder, fname + ".svg"))
                if show:
                    plt.show()
                plt.close(fig)

    def around_ripples_METAverage(
        self,
        suffixes=None,
        nameExp=None,
        against="entropy",
        around=0.5,  # seconds before and after ripple
        dt=0.01,  # time bin resolution
        smooth_window=5,  # moving average window in bins
        save=True,
        folder=None,
        show=False,
    ):
        """
        Compute METAverage around ripples, then z-score and optionally smooth the mean and std.

        Z-scoring is done **after** averaging across mice and ripples.
        """

        folder = folder or getattr(self, "folderFigures", None)
        suffixes = suffixes or getattr(self, "suffixes", [""])
        nameExps = nameExp or self.nameExp
        if isinstance(nameExps, str):
            nameExps = [nameExps]

        for suffix in suffixes:
            suffix_tag = suffix.strip("_")
            print(f"\nProcessing suffix: {suffix} (tag: {suffix_tag})")
            grouped = (
                self.results_df.copy()
                .reset_index()
                .query("phase == @suffix_tag")
                .groupby(["nameExp", "phase", "winMS"])
            )

            for (nameExp, phase, winMS), df in grouped:
                if nameExp not in nameExps:
                    print(f"Skipping nameExp {nameExp}")
                    continue
                if df.empty:
                    continue

                time_vec = np.arange(-around, around + dt, dt)
                all_peri_values = []

                # --- collect all peri-ripple traces ---
                for _, row in df.iterrows():
                    mouse_results = row["results"]

                    ws = str(winMS)
                    pkl_path = os.path.join(
                        mouse_results.projectPath.experimentPath,
                        "results",
                        ws,
                        f"decoding_results{suffix}.pkl",
                    )
                    if not os.path.exists(pkl_path):
                        continue

                    try:
                        with open(pkl_path, "rb") as f:
                            decoding_results = pickle.load(f)
                    except Exception as e:
                        print(f"Failed to load {pkl_path}: {e}")
                        continue

                    if against == "entropy":
                        values = decoding_results["Hn"].flatten()
                    elif against == "maxp":
                        values = decoding_results["maxp"].flatten()
                    else:
                        raise ValueError("against must be 'entropy' or 'maxp'")

                    times = decoding_results["times"].flatten()
                    tRipples = mouse_results.data_helper.fullBehavior["Times"].get(
                        "tRipples", None
                    )
                    if tRipples is None or len(tRipples) == 0:
                        continue

                    for tr in tRipples:
                        mask = (times >= tr - around) & (times <= tr + around)
                        if mask.any():
                            peri_times = times[mask] - tr
                            interp_values = np.interp(
                                time_vec, peri_times, values[mask]
                            )
                            all_peri_values.append(interp_values)

                    del decoding_results

                if len(all_peri_values) == 0:
                    print(
                        f"No valid ripple data for {nameExp}, phase {phase}, winMS {winMS}"
                    )
                    continue

                all_peri_values = np.vstack(
                    all_peri_values
                )  # shape: ripples × time bins

                # --- METAverage across ripples ---
                mean_trace = np.mean(all_peri_values, axis=0)
                std_trace = np.std(all_peri_values, axis=0)

                # --- z-score **after averaging** ---
                mean_trace_z = (mean_trace - np.mean(mean_trace)) / np.std(mean_trace)
                std_trace_z = std_trace / np.std(mean_trace)  # normalized std

                # --- optional smoothing ---
                if smooth_window > 1:
                    from scipy.ndimage import uniform_filter1d

                    mean_trace_z = uniform_filter1d(mean_trace_z, size=smooth_window)
                    std_trace_z = uniform_filter1d(std_trace_z, size=smooth_window)

                # --- plot ---
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.plot(time_vec, mean_trace_z, color="blue", lw=2)
                ax.fill_between(
                    time_vec,
                    mean_trace_z - std_trace_z,
                    mean_trace_z + std_trace_z,
                    color="blue",
                    alpha=0.3,
                )
                ax.axvline(0, color="black", linestyle="--", lw=1)
                ax.set_xlabel("Time around ripple (s)")
                ax.set_ylabel(f"Z-scored {against} (METAverage)")
                ax.set_title(f"{nameExp} | phase: {phase} | winMS: {winMS}")
                fig.tight_layout()

                if save and folder is not None:
                    fname = f"real_METAverage_{suffix_tag}_{nameExp}_win{winMS}_{against}_zscored"
                    fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
                    fig.savefig(os.path.join(folder, fname + ".svg"))
                if show:
                    plt.show()
                plt.close(fig)

    def correlation_global_predictions(
        self,
        against="entropy",
        error_type="lin",
        mode="full",
        speed="all",
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        save=True,
        folder=None,
        show=False,
        zscore=False,
        max_points=50000,
    ):
        """
        Global point-by-point correlation.
        If data exceeds max_points, it subsamples to keep plotting fast and meaningful.
        """
        from scipy.stats import linregress

        folder = folder or getattr(self, "folderFigures", None)
        df = self.results_df.copy().reset_index(drop=False)

        # --- apply filters ---
        if suffixes:
            df = df[df["phase"].isin([s.strip("_") for s in suffixes])]
        if nameExps:
            df = df[df["nameExp"].isin(nameExps)]
        if winMS_list:
            df = df[df["winMS"].isin(winMS_list)]

        col_error = "lin_error" if error_type == "lin" else "error"
        all_data: List[pd.DataFrame] = []

        for _, row in df.iterrows():
            x_full = (
                row["entropy"].flatten()
                if against == "entropy"
                else row["maxp"].flatten()
            )
            y_full = row[col_error]

            # 3. Apply Masking
            mask = np.ones_like(y_full, dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask &= row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if mode == "selected" and "predLoss" in row:
                mask &= (
                    row["predLoss"] <= row["predLossThreshold"]
                )  # WARNING: we might need to change this to >= depending on how the threshold is defined

            x_masked, y_masked = x_full[mask], y_full[mask]

            if zscore and len(x_masked) > 0:
                x_masked = (x_masked - np.nanmean(x_masked)) / (
                    np.nanstd(x_masked) + 1e-9
                )

            if len(x_masked) > 0:
                all_data.append(
                    pd.DataFrame(
                        {
                            "x": x_masked,
                            "y": y_masked,
                            "phase": row["phase"],
                            "mouse": row["mouse_name"],
                        }
                    )
                )

        if not all_data:
            print("No data found.")
            return

        full_df = pd.concat(all_data, ignore_index=True).dropna(subset=["x", "y"])

        total_count = full_df.shape[0]

        # --- Smart Subsampling ---
        if total_count > max_points:
            print(
                f"Downsampling for visualization: {total_count} -> {max_points} points."
            )
            plot_df = full_df.sample(n=max_points, random_state=42)
        else:
            plot_df = full_df

        # --- Plotting ---
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.scatterplot(
            data=plot_df,
            x="x",
            y="y",
            hue="phase",
            alpha=0.2,
            s=5,
            edgecolor=None,
            ax=ax,
            rasterized=True,
        )

        # --- Global Stats (always on the FULL dataset, not just the subset) ---
        slope, intercept, r_val, p_val, _ = linregress(full_df["x"], full_df["y"])
        line_x = np.array([full_df["x"].min(), full_df["x"].max()])
        ax.plot(
            line_x,
            intercept + slope * line_x,
            color="black",
            lw=2.5,
            ls="--",
            label=f"Global R={r_val:.3f}\np={p_val:.2e}\nN={total_count}",
        )

        ax.set_title(
            f"Global Correlation: {against} vs {error_type}\n({mode} mode, {speed} speed)"
        )
        ax.set_xlabel(against)
        ax.set_ylabel(f"Error ({error_type})")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

        plt.tight_layout()
        if save and folder:
            fig.savefig(
                os.path.join(folder, f"global_pointwise_{against}.png"), dpi=200
            )
        if show:
            plt.show()

        plt.close(fig)

    def correlation_global_spikes(
        self,
        against="entropy",  # "entropy", "maxp", or "error"
        error_type="lin",  # "lin" for linear error
        mode="all",  # "selected" or "full"
        speed="all",  # "fast", "slow", "all"
        suffixes=None,  # list of suffixes to select (phase)
        nameExps=None,  # list of nameExp to include
        winMS_list=None,  # list of winMS to include
        save=True,
        folder=None,
        show=False,
        zscore=False,
        max_points=50000,  # Max points to plot (meaningful subsampling)
    ):
        """
        Correlate decoder values (entropy/maxp/error) with spike counts globally.
        Every point is one single prediction time-bin across all sessions.
        """
        from scipy.stats import linregress

        folder = folder or getattr(self, "folderFigures", None)
        df = self.results_df.copy()

        # --- apply filters ---
        if suffixes is not None:
            suffix_tags = [s.strip("_") for s in suffixes]
            df = df[df["phase"].isin(suffix_tags)]
        if nameExps is not None:
            df = df[df["nameExp"].isin(nameExps)]
        if winMS_list is not None:
            df = df[df["winMS"].isin(winMS_list)]

        col_error = "lin_error" if error_type == "lin" else "error"
        all_sessions_data: List[pd.DataFrame] = []

        for _, row in df.iterrows():
            mouse_results = row["results"]
            ws = str(row["winMS"])
            suffix = f"_{row['phase']}"
            pkl_path = os.path.join(
                mouse_results.projectPath.experimentPath,
                "results",
                ws,
                f"decoding_results{suffix}.pkl",
            )
            if not os.path.exists(pkl_path):
                continue

            try:
                with open(pkl_path, "rb") as f:
                    decoding_results = pickle.load(f)
            except Exception as e:
                print(f"Failed to load {pkl_path}: {e}")
                continue

            # --- apply masks ---
            mask = np.ones_like(row[col_error], dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask &= row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if mode == "selected" and "predLoss" in row and "predLossThreshold" in row:
                mask &= (
                    row["predLoss"] <= row["predLossThreshold"]
                )  # WARNING: we might need to change this to >= depending on how the threshold is defined

            # 1. Extract Spikes
            clusters_time_file = os.path.join(
                mouse_results.folderResult, "clusters_time_pre_wTrain_False.pkl"
            )
            try:
                try:
                    with open(clusters_time_file, "rb") as f:
                        clusters_time = pickle.load(f)
                except FileNotFoundError:
                    clusters_time_file = os.path.abspath(
                        os.path.join(
                            mouse_results.folderResult,
                            "..",
                            "..",
                            "last_bayes",
                            "results",
                            f"clusters_time_pre_wTrain_{'True' if row['phase'] == 'training' else 'False'}.pkl",
                        )
                    )
                    with open(clusters_time_file, "rb") as f:
                        clusters_time = pickle.load(f)
            except Exception as e:
                print(f"Failed to load spikes for {row['mouse_name']}: {e}")
                continue

            times = decoding_results["times"].flatten()
            spikes_count = np.zeros_like(times, dtype=float)
            for cl_time in clusters_time:
                spikes_count += np.histogram(
                    cl_time,
                    bins=np.append(times, times[-1] + np.median(np.diff(times))),
                )[0]

            # 2. Extract 'Against' variable
            if against in ["entropy", "maxp"]:
                val_array = (
                    decoding_results["Hn"].flatten()
                    if against == "entropy"
                    else decoding_results["maxp"].flatten()
                )
            elif against == "error":
                val_array = row[col_error]

            # 3. Apply mask and collect raw points
            x_raw = val_array[mask]
            y_raw = spikes_count[mask]

            if zscore and len(x_raw) > 0:
                x_raw = (x_raw - np.nanmean(x_raw)) / (np.nanstd(x_raw) + 1e-9)
                y_raw = (y_raw - np.nanmean(y_raw)) / (np.nanstd(y_raw) + 1e-9)

            if len(x_raw) > 0:
                all_sessions_data.append(
                    pd.DataFrame(
                        {
                            "x": x_raw,
                            "y": y_raw,
                            "phase": row["phase"],
                            "nameExp": row["nameExp"],
                        }
                    )
                )

            del decoding_results

        if not all_sessions_data:
            print("No data available for this selection.")
            return

        full_df = pd.concat(all_sessions_data, ignore_index=True).dropna()

        total_points = len(full_df)

        # --- Smart Subsampling for Visualization ---
        if total_points > max_points:
            print(f"Plotting {max_points} / {total_points} points for clarity.")
            plot_df = full_df.sample(n=max_points, random_state=42)
        else:
            plot_df = full_df

        # --- Plot ---
        fig, ax = plt.subplots(figsize=(10, 7))

        # rasterized=True keeps the SVG file size small by rendering points as a bitmap
        sns.scatterplot(
            data=plot_df,
            x="x",
            y="y",
            hue="phase",
            style="nameExp",
            s=10,
            alpha=0.3,
            ax=ax,
            palette="tab10",
            rasterized=True,
            edgecolor=None,
        )

        # --- Global Regression (computed on ALL data, not just sampled) ---
        slope, intercept, r_val, p_val, _ = linregress(full_df["x"], full_df["y"])
        x_range = np.array([full_df["x"].min(), full_df["x"].max()])
        ax.plot(x_range, intercept + slope * x_range, color="black", lw=2, ls="--")

        ax.set_xlabel(f"{against}{' (z-scored)' if zscore else ''}")
        ax.set_ylabel("Spike Count (per bin)")
        ax.set_title(
            f"Global Correlation: {against} vs Spikes\n(N={total_points} bins, R={r_val:.3f}, p={p_val:.2e})"
        )

        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        fig.tight_layout()

        if save and folder is not None:
            fname = f"global_corr_{against}_vs_spikes_{mode}_{speed}"
            fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
            fig.savefig(os.path.join(folder, fname + ".svg"))

        if show:
            plt.show()
        plt.close(fig)

    def barplot_correlation_spikes(
        self,
        against="entropy",  # "entropy", "maxp", or "error"
        error_type="lin",  # "lin" for linear error
        mode="full",  # "selected" or "full"
        speed="all",  # "fast", "slow", "all"
        suffixes=None,  # list of suffixes/phases
        nameExps=None,  # list of nameExps
        winMS_list=None,  # list of winMS
        hue="winMS",
        save=True,
        folder=None,
        show=False,
        zscore=False,
    ):
        """
        Compute a global correlation between decoder variables and spikes.
        Instead of averaging R-values per mouse, it pools all time-bins for each
        category (Phase/WinMS) to get a true point-by-point global correlation.
        """
        from scipy.stats import spearmanr

        folder = folder or getattr(self, "folderFigures", None)
        df = self.results_df.copy()

        # --- apply filters ---
        if suffixes is not None:
            suffix_tags = [s.strip("_") for s in suffixes]
            df = df[df["phase"].isin(suffix_tags)]
        if nameExps is not None:
            df = df[df["nameExp"].isin(nameExps)]
        if winMS_list is not None:
            df = df[df["winMS"].isin(winMS_list)]

        col_error = "lin_error" if error_type == "lin" else "error"

        # Dictionary to pool raw data points: key is (phase, hue_val)
        pooled_data = {}

        for _, row in df.iterrows():
            mouse_results = row["results"]
            ws = str(row["winMS"])
            suffix = f"_{row['phase']}"
            pkl_path = os.path.join(
                mouse_results.projectPath.experimentPath,
                "results",
                ws,
                f"decoding_results{suffix}.pkl",
            )
            if not os.path.exists(pkl_path):
                continue

            try:
                with open(pkl_path, "rb") as f:
                    decoding_results = pickle.load(f)
            except Exception:
                continue

            # --- apply masks ---
            mask = np.ones_like(row[col_error], dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask &= row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if mode == "selected" and "predLoss" in row:
                mask &= (
                    row["predLoss"] <= row["predLossThreshold"]
                )  # WARNING: we might need to change this to >= depending on how the threshold is defined

            # --- extract variables ---
            if against in ["entropy", "maxp"]:
                val_array = (
                    decoding_results["Hn"].flatten()
                    if against == "entropy"
                    else decoding_results["maxp"].flatten()
                )
            elif against == "error":
                val_array = row[col_error]

            val_array = val_array[mask]

            # --- load spikes ---
            clusters_time_file = os.path.join(
                mouse_results.folderResult, "clusters_time_pre_wTrain_False.pkl"
            )
            if not os.path.exists(clusters_time_file):
                # Fallback path logic
                clusters_time_file = os.path.abspath(
                    os.path.join(
                        mouse_results.folderResult,
                        "..",
                        "..",
                        "last_bayes",
                        "results",
                        f"clusters_time_pre_wTrain_{'True' if row['phase'] == 'training' else 'False'}.pkl",
                    )
                )

            try:
                with open(clusters_time_file, "rb") as f:
                    clusters_time = pickle.load(f)
            except Exception:
                continue

            times = decoding_results["times"].flatten()
            spikes_count = np.zeros_like(times, dtype=float)
            for cl_time in clusters_time:
                spikes_count += np.histogram(
                    cl_time,
                    bins=np.append(times, times[-1] + np.median(np.diff(times))),
                )[0]
            spikes_count = spikes_count[mask]

            if len(val_array) == 0 or len(spikes_count) == 0:
                continue

            if zscore:
                val_array = (val_array - np.nanmean(val_array)) / (
                    np.nanstd(val_array) + 1e-9
                )
                spikes_count = (spikes_count - np.nanmean(spikes_count)) / (
                    np.nanstd(spikes_count) + 1e-9
                )

            # --- Pooling ---
            group_key = (row["phase"], row[hue])
            if group_key not in pooled_data:
                pooled_data[group_key] = {"x": [], "y": []}

            pooled_data[group_key]["x"].extend(val_array)
            pooled_data[group_key]["y"].extend(spikes_count)

        # --- Compute Correlation on Pooled Data ---
        final_corrs = []
        for (phase, h_val), data in pooled_data.items():
            r, p = spearmanr(data["x"], data["y"])
            final_corrs.append(
                {
                    "phase": phase,
                    hue: h_val,
                    "correlation": r,
                    "p_value": p,
                    "n_points": len(data["x"]),
                }
            )

        if not final_corrs:
            print("No correlations computed.")
            return

        corr_df = pd.DataFrame(final_corrs)

        # --- Plotting ---
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=corr_df,
            x="phase",
            y="correlation",
            hue=hue,
            ax=ax,
            palette="tab10",
            order=sorted(corr_df["phase"].unique()),
        )

        ax.set_ylabel(f"Global Spearman R ({against} vs Spikes)")
        ax.set_xlabel("Phase")
        ax.set_title(
            f"Global Point-by-Point Correlation\n(Total bins pooled per {hue})"
        )

        # Add N labels on top of bars
        for i, p in enumerate(ax.patches):
            if p.get_height() != 0:
                ax.annotate(
                    f"n={corr_df.iloc[i]['n_points']:.0e}",
                    (p.get_x() + p.get_width() / 2.0, p.get_height()),
                    ha="center",
                    va="baseline",
                    fontsize=8,
                    color="black",
                    xytext=(0, 5),
                    textcoords="offset points",
                )

        fig.tight_layout()

        if save and folder:
            fname = f"global_barplot_{against}_vs_spikes"
            fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    def correlation_ann_vs_bayes(
        self,
        ann_var="maxp",  # "maxp", "entropy", "lin_error", etc.
        bayes_var="bayesPred",  # "bayesPred" or "bayesProba"
        mode="selected",  # "selected" or "full"
        bayes_nameExp="new_4d_GaussianHeatMap_LinearLoss_Transformer",
        speed="all",  # "fast", "slow", "all"
        suffixes=None,  # list of phases to include
        nameExps=None,  # list of nameExps
        winMS_list=None,  # list of winMS
        save=True,
        folder=None,
        show=False,
        zscore=False,  # whether to z-score values before correlation
    ):
        """
        Compute correlation between ANN metric (maxp/entropy/error) and Bayesian predictions/probabilities.
        One point per (mouse, nameExp, phase, winMS).

        Args:
            ann_var (str): ANN variable to correlate ("maxp", "entropy", "lin_error", etc.).
            bayes_var (str): Bayesian variable ("bayesPred" or "bayesProba").
            mode (str): "selected" or "full" for error columns.
            speed (str): "fast", "slow", "all" for filtering speed.
            suffixes (list): which phases/suffixes to include.
            nameExps (list): which nameExps to include.
            winMS_list (list): which winMS to include.
            save (bool): save figure.
            folder (str): folder to save figure.
            show (bool): show figure interactively.
            zscore (bool): z-score values before correlation.
        """
        from scipy.stats import spearmanr

        folder = folder or getattr(self, "folderFigures", None)
        df = self.results_df.copy()

        # --- ensure Bayes results come only from bayes_nameExp ---
        df["use_bayes"] = df["nameExp"] == bayes_nameExp
        df.loc[~df["use_bayes"], bayes_var] = np.nan
        # --- and then apply bayes results back to all nameExps --
        # --- extract Bayes gold standard ---
        bayes_df = df[df["nameExp"] == bayes_nameExp].copy()
        bayes_df = bayes_df[["mouse", "phase", "winMS", bayes_var]]

        # rename to something neutral
        bayes_df = bayes_df.rename(columns={bayes_var: "bayes_gold"})

        # --- broadcast back to all rows ---
        df = df.merge(bayes_df, on=["mouse", "phase", "winMS"], how="left")

        # overwrite with gold everywhere
        df[bayes_var] = df["bayes_gold"]
        df = df.drop(columns=["bayes_gold"])

        # --- apply filters ---
        if suffixes is not None:
            suffix_tags = [s.strip("_") for s in suffixes]
            df = df[df["phase"].isin(suffix_tags)]
        if nameExps is not None:
            df = df[df["nameExp"].isin(nameExps)]
        if winMS_list is not None:
            df = df[df["winMS"].isin(winMS_list)]

        correlations = []

        for _, row in df.iterrows():
            mouse_results = row["results"]
            ws = str(row["winMS"])
            suffix = f"_{row['phase']}"

            # --- load ANN decoding results ---
            pkl_path = os.path.join(
                mouse_results.projectPath.experimentPath,
                "results",
                ws,
                f"decoding_results{suffix}.pkl",
            )
            if not os.path.exists(pkl_path):
                continue
            try:
                with open(pkl_path, "rb") as f:
                    decoding_results = pickle.load(f)
            except Exception as e:
                print(f"Failed to load {pkl_path}: {e}")
                continue

            # --- extract ANN variable ---
            if ann_var == "entropy":
                ann_vals = decoding_results["Hn"].flatten()
            elif ann_var == "maxp":
                ann_vals = decoding_results["maxp"].flatten()
            elif ann_var in ["lin_error", "predLoss", "linearPred"]:
                col = ann_var

                if isinstance(row[col], np.ndarray):
                    ann_vals = row[col]
                else:
                    ann_vals = np.array([row[col]])
            else:
                raise ValueError("Unknown ann_var")

            # --- apply speed mask ---
            mask = np.ones_like(ann_vals, dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask = row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if mode == "selected" and "predLoss" in row and "predLossThreshold" in row:
                mask &= (
                    row["predLoss"] <= row["predLossThreshold"]
                )  # WARNING: we might need to change this to >= depending on how the threshold is defined
            ann_vals = ann_vals[mask]

            # --- extract Bayesian variable ---
            if bayes_var not in row or row[bayes_var] is None:
                continue
            bayes_vals = row[bayes_var]

            # --- apply speed mask ---
            mask = np.ones_like(bayes_vals, dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask = row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if (
                mode == "selected"
                and "bayesProba" in row
                and "predLossThreshold" in row
            ):
                mask &= row["bayesProba"] >= row["bayesProbaThreshold"]
            bayes_vals = bayes_vals[mask]

            if isinstance(bayes_vals, np.ndarray):
                bayes_vals = bayes_vals[mask]
            else:
                bayes_vals = np.array([bayes_vals])

            if np.isnan(bayes_vals).all():
                print(
                    f"All NaN bayes_vals for {row['mouse_name']} {row['nameExp']} {row['phase']} {row['winMS']}"
                )
                continue

            # --- apply speed mask ---
            mask = np.ones_like(bayes_vals, dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask = row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if mode == "selected" and "predLoss" in row and "predLossThreshold" in row:
                mask &= row["bayesProba"] >= row["bayesProbaThreshold"]
            bayes_vals = bayes_vals[mask]

            # --- optional z-score ---
            if zscore:
                ann_vals = (ann_vals - np.nanmean(ann_vals)) / np.nanstd(ann_vals)
                bayes_vals = (bayes_vals - np.nanmean(bayes_vals)) / np.nanstd(
                    bayes_vals
                )

            # --- compute correlation per mouse × nameExp × winMS × phase ---
            if len(ann_vals) == 0 or len(bayes_vals) == 0:
                continue
            r, _ = spearmanr(ann_vals, bayes_vals)
            correlations.append(
                {
                    "mouse": row["mouse_name"],
                    "phase": row["phase"],
                    "winMS": row["winMS"],
                    "nameExp": row["nameExp"],
                    "correlation": r,
                }
            )

            del decoding_results

        if len(correlations) == 0:
            print("No correlations computed.")
            return

        corr_df = pd.DataFrame(correlations)

        # --- barplot ---
        fig, ax = plt.subplots(figsize=(8, 6))
        phase_order = sorted(corr_df["phase"].unique())
        sns.barplot(
            data=corr_df,
            x="phase",
            y="correlation",
            hue="nameExp",
            ci="sd",
            ax=ax,
            palette="tab10",
            order=phase_order,
        )
        sns.stripplot(
            data=corr_df,
            x="phase",
            y="correlation",
            hue="nameExp",
            dodge=True,
            ax=ax,
            palette="tab10",
            size=7,
            edgecolor="black",
            linewidth=0.5,
            alpha=0.8,
        )
        ax.set_ylabel(f"Spearman correlation ({ann_var} vs {bayes_var})")
        ax.set_xlabel("Phase")
        ax.set_title("ANN vs Bayesian correlation per mouse")
        ax.legend(loc="best")
        fig.tight_layout()

        if save and folder is not None:
            fname = f"correlation_{ann_var}_vs_{bayes_var}"
            fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
            fig.savefig(os.path.join(folder, fname + ".svg"))
        if show:
            plt.show()
        plt.close(fig)

    def hist2d_linpred_vs_bayes(
        self,
        ann_var="linearPred",  # "maxp", "entropy", "lin_error", etc.
        bayes_var="bayesLinPred",  # "bayesPred" or "bayesProba"
        mode="full",  # "selected" or "full"
        speed="fast",  # "fast", "slow", "all"
        suffixes=None,  # list of phases to include
        nameExps=None,  # list of nameExps
        winMS_list=None,  # list of winMS
        bins=50,  # number of bins for hist2d
        save=True,
        folder=None,
        show=False,
        normed=True,  # whether to normalize the 2D histogram
    ):
        """
        Plot a mean 2D histogram (heatmap) between ANN linear predictions and Bayesian predictions.
        Aggregated across (mouse, nameExp, phase, winMS).

        Args:
            bayes_var (str): Bayesian variable ("bayesPred" or "bayesProba").
            mode (str): "selected" or "full" for error filtering.
            speed (str): "fast", "slow", "all".
            suffixes (list): phases to include.
            nameExps (list): which experiments to include.
            winMS_list (list): which window sizes to include.
            bins (int): number of bins for hist2d.
            save (bool): save the figure.
            folder (str): folder to save figures.
            show (bool): show interactively.
            normed (bool): normalize histogram to probability density.
        """

        folder = folder or getattr(self, "folderFigures", None)
        df = self.results_df.copy()

        # --- apply filters ---
        if suffixes is not None:
            suffix_tags = [s.strip("_") for s in suffixes]
            df = df[df["phase"].isin(suffix_tags)]
        if nameExps is not None:
            df = df[df["nameExp"].isin(nameExps)]
        if winMS_list is not None:
            df = df[df["winMS"].isin(winMS_list)]

        all_ann, all_bayes = [], []

        for _, row in df.iterrows():
            mouse_results = row["results"]
            ws = str(row["winMS"])
            suffix = f"_{row['phase']}"

            # --- load decoding results (ANN) ---
            pkl_path = os.path.join(
                mouse_results.projectPath.experimentPath,
                "results",
                ws,
                f"decoding_results{suffix}.pkl",
            )
            if not os.path.exists(pkl_path):
                continue
            try:
                with open(pkl_path, "rb") as f:
                    decoding_results = pickle.load(f)
            except Exception as e:
                print(f"Failed to load {pkl_path}: {e}")
                continue

            # --- ANN linpred ---
            if not (ann_var in decoding_results or ann_var in row):
                continue
            try:
                ann_vals = decoding_results[ann_var].flatten()
            except KeyError:
                ann_vals = row[ann_var]

            # --- apply speed mask if needed ---
            mask = np.ones_like(ann_vals, dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask = row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if mode == "selected" and "predLoss" in row and "predLossThreshold" in row:
                mask &= (
                    row["predLoss"] <= row["predLossThreshold"]
                )  # WARNING: we might need to change this to >= depending on how the threshold is defined

            ann_vals = ann_vals[mask]

            # --- Bayesian variable ---
            if bayes_var not in row or row[bayes_var] is None:
                continue
            bayes_vals = row[bayes_var]
            mask = np.ones_like(bayes_vals, dtype=bool)
            if speed in ["fast", "slow"] and "speedMask" in row:
                mask = row["speedMask"] if speed == "fast" else ~row["speedMask"]
            if (
                mode == "selected"
                and "bayesProba" in row
                and "predLossThreshold" in row
            ):
                mask &= row["bayesProba"] >= row["bayesProbaThreshold"]

            if isinstance(bayes_vals, np.ndarray):
                bayes_vals = bayes_vals[mask]
            else:
                bayes_vals = np.array([bayes_vals])

            if len(ann_vals) == 0 or len(bayes_vals) == 0:
                continue

            all_ann.append(ann_vals)
            all_bayes.append(bayes_vals)

            del decoding_results

        if not all_ann:
            print("No data to plot hist2d.")
            return

        # --- concatenate all mice/conditions ---
        all_ann = np.concatenate(all_ann)
        all_bayes = np.concatenate(all_bayes)

        # --- 2D histogram ---
        H, xedges, yedges = np.histogram2d(
            all_bayes, all_ann, bins=bins, density=normed
        )

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(
            H.T,
            origin="lower",
            aspect="auto",
            extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
            cmap="viridis",
        )
        plt.colorbar(im, ax=ax, label="Density" if normed else "Counts")
        ax.set_xlabel(f"{bayes_var}")
        ax.set_ylabel("ANN linPred")
        ax.set_title("Mean 2D correlation: ANN linpred vs Bayesian predictions")

        fig.tight_layout()
        if save and folder is not None:
            fname = f"hist2d_linpred_vs_{bayes_var}"
            fig.savefig(os.path.join(folder, fname + ".png"), dpi=150)
            fig.savefig(os.path.join(folder, fname + ".svg"))
        if show:
            plt.show()
        plt.close(fig)

    def plot_ann_pred_by_stride_and_phase(
        self,
        phase_list=None,
        stride_list=None,
        winMS_list=None,
        folder=None,
        show=False,
        reduce_fn="median",  # function to reduce errors within each group
    ):
        # --- Filter relevant rows first ---
        df = self.results_df.copy()
        if phase_list is not None:
            phase_list = phase_list if isinstance(phase_list, list) else [phase_list]
            df = df[df["phase"].isin(phase_list)]
        if stride_list is not None:
            stride_list = (
                stride_list if isinstance(stride_list, list) else [stride_list]
            )
            df = df[df["stride"].isin(stride_list)]
        if winMS_list is not None:
            winMS_list = winMS_list if isinstance(winMS_list, list) else [winMS_list]
            winMS_list = [int(w) for w in winMS_list]
            df = df[df["winMS"].astype(int).isin(winMS_list)]

        # --- helper to get speed mask from training phase ---
        def get_speed_mask(row, df):
            res = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == 'training' "
                "and winMS == @row.winMS and stride == @row.stride"
            )["results"]
            if len(res) == 0:
                return None
            return (
                res.iloc[0]
                .data_helper.fullBehavior["Times"]["speedFilter"]
                .flatten()[row.posIndex_NN]
            )

        # --- helper to get true training mask ---
        def get_true_train_mask(row, df):
            res = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == 'training' "
                "and winMS == @row.winMS and stride == @row.stride"
            )["results"]
            if len(res) == 0:
                return None
            train_mask = res.iloc[0].data_helper.fullBehavior["Times"]["trainEpochs"]
            return inEpochsMask(row.timeNN, train_mask)

        # --- compute mean errors ---
        errors = []
        for (mouse, phase, winMS, stride), group in df.groupby(
            ["mouse_manipe", "phase", "winMS", "stride"]
        ):
            # Build mask (vector of booleans, same length as group)
            speed_mask = group.apply(lambda r: get_speed_mask(r, df), axis=1)
            mask = np.array(speed_mask.tolist(), dtype=bool)

            if phase == "training":
                train_mask = group.apply(lambda r: get_true_train_mask(r, df), axis=1)
                mask = mask & np.array(train_mask.tolist(), dtype=bool)

            lin_true = np.array(group["linearTrue"].tolist())[mask]
            lin_pred = np.array(group["linearPred"].tolist())[mask]

            if len(lin_true) > 0:
                if reduce_fn == "mean":
                    mean_err = np.mean(np.abs(lin_true - lin_pred))
                elif reduce_fn == "median":
                    mean_err = np.median(np.abs(lin_true - lin_pred))
                else:
                    raise ValueError("reduce_fn must be 'mean' or 'median'")
                errors.append([mouse, phase, winMS, stride, mean_err])

        err_df = pd.DataFrame(
            errors,
            columns=[
                "mouse_manipe",
                "phase",
                "winMS",
                "stride",
                "mean_error" if reduce_fn == "mean" else "median_error",
            ],
        )

        fig, ax = plt.subplots()
        # Draw boxplot
        sns.boxplot(
            data=err_df,
            x="stride",
            y="mean_error" if reduce_fn == "mean" else "median_error",
            hue="phase",
            showcaps=False,
            showfliers=False,
            order=stride_list if stride_list is not None else ["1", "2", "4"],
            hue_order=phase_list if phase_list is not None else ["training", "pre"],
            ax=ax,
        )

        # Draw scatter
        strip = sns.stripplot(
            data=err_df,
            x="stride",
            y="mean_error" if reduce_fn == "mean" else "median_error",
            hue="phase",
            dodge=True,
            marker="o",
            linewidth=1,
            edgecolor="k",
            alpha=0.7,
            order=stride_list if stride_list is not None else ["1", "2", "4"],
            hue_order=phase_list if phase_list is not None else ["training", "pre"],
            ax=ax,
        )

        # Now connect corresponding dots across phases
        # Extract positions from the scatter artists
        paths = strip.collections  # one PathCollection per hue per x

        # Build a lookup: (stride, phase) -> list of (x, y) coords
        coords = {}
        x_ticks = stride_list if stride_list is not None else ["1", "2", "4"]
        phases = phase_list if phase_list is not None else ["training", "pre"]
        len(phases)

        for i, (stride, phase) in enumerate([(s, p) for s in x_ticks for p in phases]):
            coll = paths[i]
            offsets = coll.get_offsets()
            coords[(stride, phase)] = offsets
            # --- connect dots ---
        if len(phase_list) > 1:
            # case 1: connect across phases
            for (mouse, winMS, stride), sub in err_df.groupby(
                ["mouse_manipe", "winMS", "stride"]
            ):
                if set(sub["phase"]) >= set(phase_list):  # both phases present
                    pts = []
                    for _, row in sub.iterrows():
                        stride_val = str(row["stride"])
                        phase_val = row["phase"]
                        arr = coords[(stride_val, phase_val)]
                        idx = np.argmin(
                            np.abs(
                                arr[:, 1]
                                - row[
                                    (
                                        "mean_error"
                                        if reduce_fn == "mean"
                                        else "median_error"
                                    )
                                ]
                            )
                        )
                        pts.append(arr[idx])
                    if len(pts) == len(phase_list):
                        ax.plot(
                            [p[0] for p in pts],
                            [p[1] for p in pts],
                            color="gray",
                            alpha=0.6,
                            linewidth=1,
                        )

        else:
            # case 2: connect across strides (same mouse+winMS, one phase only)
            phase = phase_list[0]
            for (mouse, winMS), sub in err_df.query("phase == @phase").groupby(
                ["mouse_manipe", "winMS"]
            ):
                pts = []
                for _, row in sub.iterrows():
                    stride_val = str(row["stride"])
                    arr = coords[(stride_val, phase)]
                    idx = np.argmin(
                        np.abs(
                            arr[:, 1]
                            - row[
                                (
                                    "mean_error"
                                    if reduce_fn == "mean"
                                    else "median_error"
                                )
                            ]
                        )
                    )
                    pts.append(arr[idx])
                if len(pts) > 1:
                    pts = sorted(pts, key=lambda x: x[0])  # sort by x-position (stride)
                    ax.plot(
                        [p[0] for p in pts],
                        [p[1] for p in pts],
                        color="gray",
                        alpha=0.6,
                        linewidth=1,
                    )
        # Now loop over each mouse/winMS/stride and connect
        for (mouse, winMS, stride), sub in err_df.groupby(
            ["mouse_manipe", "winMS", "stride"]
        ):
            if len(sub) == 2:  # both phases present
                pts = []
                for _, row in sub.iterrows():
                    stride_val = str(row["stride"])
                    phase_val = row["phase"]
                    # find closest point (match y)
                    arr = coords[(stride_val, phase_val)]
                    idx = np.argmin(
                        np.abs(
                            arr[:, 1]
                            - row[
                                (
                                    "mean_error"
                                    if reduce_fn == "mean"
                                    else "median_error"
                                )
                            ]
                        )
                    )
                    pts.append(arr[idx])
                if len(pts) == 2:
                    ax.plot(
                        [pts[0][0], pts[1][0]],
                        [pts[0][1], pts[1][1]],
                        color="gray",
                        alpha=0.6,
                        linewidth=1,
                    )

        # --- outlier labeling ---
        df_phase = err_df.copy()
        df_phase = df_phase.rename(columns={"mouse_manipe": "mouse"})
        df_metric = df_phase[
            ["stride", "mouse", "mean_error" if reduce_fn == "mean" else "median_error"]
        ].dropna()

        for stride in stride_list:
            vals = df_metric[df_metric["stride"] == stride][
                "mean_error" if reduce_fn == "mean" else "median_error"
            ].dropna()
            if vals.empty:
                continue
            fliers = [y for stat in boxplot_stats(vals) for y in stat["fliers"]]
            for outlier in fliers:
                outlier_rows = df_metric[
                    (df_metric["stride"] == stride)
                    & (
                        df_metric[
                            "mean_error" if reduce_fn == "mean" else "median_error"
                        ]
                        == outlier
                    )
                ]
                for _, row in outlier_rows.iterrows():
                    x = stride_list.index(stride)
                    ax.annotate(
                        row["mouse"],
                        xy=(
                            x,
                            row[
                                "mean_error" if reduce_fn == "mean" else "median_error"
                            ],
                        ),
                        xytext=(6, 6),
                        textcoords="offset points",
                        fontsize=10,
                        color="red",
                    )

        plt.xlabel("Stride")
        plt.ylabel(
            "Mean Linear Error" if reduce_fn == "mean" else "Median Linear Error"
        )
        plt.title(
            "Mean LinError (Pred vs True) filtered by speed_mask"
            if reduce_fn == "mean"
            else "Median LinError (Pred vs True) filtered by speed_mask"
        )
        plt.legend(title="Dataset")
        plt.tight_layout()
        if folder is not None:
            plt.savefig(
                os.path.join(folder, f"{reduce_fn}_linError_by_stride_and_phase.png"),
                dpi=150,
            )
            plt.savefig(
                os.path.join(folder, f"{reduce_fn}_linError_by_stride_and_phase.svg")
            )
        if show:
            plt.show()

    def plot_ann_pred_by_stride_and_winMS(
        self,
        phase_list=None,
        stride_list=None,
        winMS_list=None,
        folder=None,
        show=False,
        reduce_fn="median",  # function to reduce errors within each group
    ):
        # --- Filter relevant rows first ---
        df = self.results_df.copy()
        if phase_list is not None:
            phase_list = phase_list if isinstance(phase_list, list) else [phase_list]
            df = df[df["phase"].isin(phase_list)]
        else:
            phase_list = sorted(df["phase"].unique().tolist())
        if stride_list is not None:
            stride_list = (
                stride_list if isinstance(stride_list, list) else [stride_list]
            )
            df = df[df["stride"].isin(stride_list)]
        else:
            stride_list = sorted(df["stride"].unique().tolist())
        if winMS_list is not None:
            winMS_list = winMS_list if isinstance(winMS_list, list) else [winMS_list]
            winMS_list = [int(w) for w in winMS_list]
            df = df[df["winMS"].astype(int).isin(winMS_list)]
        else:
            winMS_list = sorted(df["winMS"].astype(int).unique().tolist())

        # --- helper to get speed mask from training phase ---
        def get_speed_mask(row, df):
            res = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == 'training' "
                "and winMS == @row.winMS and stride == @row.stride"
            )["results"]
            if len(res) == 0:
                return None
            return (
                res.iloc[0]
                .data_helper.fullBehavior["Times"]["speedFilter"]
                .flatten()[row.posIndex_NN]
            )

        # --- helper to get true training mask ---
        def get_true_train_mask(row, df):
            res = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == 'training' "
                "and winMS == @row.winMS and stride == @row.stride"
            )["results"]
            if len(res) == 0:
                return None
            train_mask = res.iloc[0].data_helper.fullBehavior["Times"]["trainEpochs"]
            return inEpochsMask(row.timeNN, train_mask)

        # --- compute errors using reduce_fn ---
        errors = []
        for (mouse, phase, winMS, stride), group in df.groupby(
            ["mouse_manipe", "phase", "winMS", "stride"]
        ):
            speed_mask = group.apply(lambda r: get_speed_mask(r, df), axis=1)
            mask = np.array(speed_mask.tolist(), dtype=bool)

            if phase == "training":
                train_mask = group.apply(lambda r: get_true_train_mask(r, df), axis=1)
                mask = mask & np.array(train_mask.tolist(), dtype=bool)

            lin_true = np.array(group["linearTrue"].tolist())[mask]
            lin_pred = np.array(group["linearPred"].tolist())[mask]

            if len(lin_true) > 0:
                if reduce_fn == "mean":
                    err_val = np.mean(np.abs(lin_true - lin_pred))
                elif reduce_fn == "median":
                    err_val = np.median(np.abs(lin_true - lin_pred))
                else:
                    raise ValueError("reduce_fn must be 'mean' or 'median'")
                errors.append([mouse, phase, winMS, stride, err_val])

        err_df = pd.DataFrame(
            errors,
            columns=[
                "mouse_manipe",
                "phase",
                "winMS",
                "stride",
                "mean_error" if reduce_fn == "mean" else "median_error",
            ],
        )

        fig, ax = plt.subplots()
        # Draw boxplot
        sns.boxplot(
            data=err_df,
            x="stride",
            y="mean_error" if reduce_fn == "mean" else "median_error",
            hue="winMS",
            showcaps=False,
            showfliers=False,
            order=stride_list if stride_list is not None else ["1", "2", "4"],
            hue_order=winMS_list if winMS_list is not None else ["36", "108", "252"],
            ax=ax,
        )

        # Draw scatter
        strip = sns.stripplot(
            data=err_df,
            x="stride",
            y="mean_error" if reduce_fn == "mean" else "median_error",
            hue="winMS",
            dodge=True,
            marker="o",
            linewidth=1,
            edgecolor="k",
            alpha=0.7,
            order=stride_list if stride_list is not None else ["1", "2", "4"],
            hue_order=winMS_list if winMS_list is not None else ["36", "108", "252"],
            ax=ax,
        )

        # Now connect corresponding dots across winMSs
        paths = strip.collections  # one PathCollection per hue per x

        # Build a lookup: (stride, winMS) -> list of (x, y) coords
        coords = {}
        x_ticks = stride_list if stride_list is not None else ["1", "2", "4"]
        winMSs = winMS_list if winMS_list is not None else ["36", "108", "252"]
        len(winMSs)

        for i, (stride, winMS) in enumerate([(s, p) for s in x_ticks for p in winMSs]):
            coll = paths[i]
            offsets = coll.get_offsets()
            coords[(stride, winMS)] = offsets

        if len(winMS_list) > 1:
            # case 1: connect across winMSs
            for (mouse, phase, stride), sub in err_df.groupby(
                ["mouse_manipe", "phase", "stride"]
            ):
                if set(sub["winMS"]) >= set(winMS_list):
                    pts = []
                    for _, row in sub.iterrows():
                        stride_val = str(row["stride"])
                        winMS_val = row["winMS"]
                        arr = coords[(stride_val, winMS_val)]
                        idx = np.argmin(
                            np.abs(
                                arr[:, 1]
                                - row[
                                    "mean_error"
                                    if reduce_fn == "mean"
                                    else "median_error"
                                ]
                            )
                        )
                        pts.append(arr[idx])
                    if len(pts) == len(winMS_list):
                        ax.plot(
                            [p[0] for p in pts],
                            [p[1] for p in pts],
                            color="gray",
                            alpha=0.6,
                            linewidth=1,
                        )

        else:
            # case 2: connect across strides (same mouse+winMS, one winMS only)
            winMS = winMS_list[0]
            for (mouse, phase), sub in err_df.query("winMS == @winMS").groupby(
                ["mouse_manipe", "phase"]
            ):
                pts = []
                for _, row in sub.iterrows():
                    stride_val = str(row["stride"])
                    arr = coords[(stride_val, winMS)]
                    idx = np.argmin(
                        np.abs(
                            arr[:, 1]
                            - row[
                                "mean_error" if reduce_fn == "mean" else "median_error"
                            ]
                        )
                    )
                    pts.append(arr[idx])
                if len(pts) > 1:
                    pts = sorted(pts, key=lambda x: x[0])  # sort by x-position (stride)
                    ax.plot(
                        [p[0] for p in pts],
                        [p[1] for p in pts],
                        color="gray",
                        alpha=0.6,
                        linewidth=1,
                    )
        # Now loop over each mouse/phase/stride and connect
        for (mouse, phase, stride), sub in err_df.groupby(
            ["mouse_manipe", "phase", "stride"]
        ):
            if len(sub) == 2:  # both winMSs present
                pts = []
                for _, row in sub.iterrows():
                    stride_val = str(row["stride"])
                    winMS_val = row["winMS"]
                    arr = coords[(stride_val, winMS_val)]
                    idx = np.argmin(
                        np.abs(
                            arr[:, 1]
                            - row[
                                "mean_error" if reduce_fn == "mean" else "median_error"
                            ]
                        )
                    )
                    pts.append(arr[idx])
                if len(pts) == 2:
                    ax.plot(
                        [pts[0][0], pts[1][0]],
                        [pts[0][1], pts[1][1]],
                        color="gray",
                        alpha=0.6,
                        linewidth=1,
                    )

        # --- outlier labeling ---
        df_winMS = err_df.copy()
        df_winMS = df_winMS.rename(columns={"mouse_manipe": "mouse"})
        # Filter the dataframe to relevant columns
        df_winMS = df_winMS[
            ["stride", "mouse", "mean_error" if reduce_fn == "mean" else "median_error"]
        ].dropna()

        # Uncomment to annotate outliers
        # for stride in stride_list:
        #     vals = df_metric[df_metric["stride"] == stride][
        #         "mean_error" if reduce_fn == "mean" else "median_error"
        #     ].dropna()
        #     if vals.empty:
        #         continue
        #     fliers = [y for stat in boxplot_stats(vals) for y in stat["fliers"]]
        #     for outlier in fliers:
        #         outlier_rows = df_metric[
        #             (df_metric["stride"] == stride)
        #             & (
        #                 df_metric[
        #                     "mean_error" if reduce_fn == "mean" else "median_error"
        #                 ]
        #                 == outlier
        #             )
        #         ]
        #         for _, row in outlier_rows.iterrows():
        #             x = stride_list.index(stride)
        #             ax.annotate(
        #                 row["mouse"],
        #                 xy=(x, row["mean_error" if reduce_fn == "mean" else "median_error"]),
        #                 xytext=(6, 6),
        #                 textcoords="offset points",
        #                 fontsize=10,
        #                 color="red",
        #             )

        plt.xlabel("Stride")
        plt.ylabel(
            "Mean Linear Error" if reduce_fn == "mean" else "Median Linear Error"
        )
        plt.title(
            "Mean LinError (Pred vs True) filtered by speed_mask"
            if reduce_fn == "mean"
            else "Median LinError (Pred vs True) filtered by speed_mask"
        )
        plt.legend(title="Window Size (ms)")
        plt.tight_layout()
        if folder is not None:
            plt.savefig(
                os.path.join(folder, f"{reduce_fn}_linError_by_stride_and_winMS.png"),
                dpi=150,
            )
            plt.savefig(
                os.path.join(folder, f"{reduce_fn}_linError_by_stride_and_winMS.svg")
            )
        if show:
            plt.show()

    def plot_ann_pred_by_phase_and_winMS(
        self,
        phase_list=None,
        stride_list=None,
        winMS_list=None,
        folder=None,
        show=False,
        add_bayes=False,
        bayes_nameExp="new_4d_GaussianHeatMap_LinearLoss_Transformer",
        ax=None,
        entropy_thresh_pct=None,
        chance_level=None,
        palette="Set1",
        alpha=1,
        by="entropy",
        reduce_fn="median",  # function to reduce errors within each group
    ):
        # --- Filter relevant rows first ---
        df = self.results_df.copy().reset_index(drop=False)
        if phase_list is not None:
            tmp_phase_list = (
                phase_list if isinstance(phase_list, list) else [phase_list]
            )
            if "training" not in tmp_phase_list:
                tmp_phase_list = ["training"] + tmp_phase_list
            df = df[df["phase"].isin(tmp_phase_list)]
        else:
            phase_list = sorted(df["phase"].unique().tolist())
        if stride_list is not None:
            stride_list = (
                stride_list if isinstance(stride_list, list) else [stride_list]
            )
            df = df[df["stride"].isin(stride_list)]
        else:
            stride_list = sorted(df["stride"].unique().tolist())

        if len(stride_list) > 1:
            raise ValueError(
                "Warning: Multiple strides found. Consider filtering by a single stride for clarity."
            )

        if winMS_list is not None:
            winMS_list = winMS_list if isinstance(winMS_list, list) else [winMS_list]
            winMS_list = [int(w) for w in winMS_list]
            df = df[df["winMS"].astype(int).isin(winMS_list)]
        else:
            winMS_list = sorted(df["winMS"].astype(int).unique().tolist())

        if add_bayes:
            # Filter for bayes_nameExp
            bayes_df = self.results_df[
                self.results_df["nameExp"] == bayes_nameExp
            ].copy()

        # --- helper to get speed mask from training phase ---
        def get_speed_mask(row, df):
            res = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == 'training' "
                "and winMS == @row.winMS and stride == @row.stride"
            )["results"]
            if len(res) == 0:
                return None
            return (
                res.iloc[0]
                .data_helper.fullBehavior["Times"]["speedFilter"]
                .flatten()
                .reshape(-1)[row.posIndex_NN]
                .flatten()
            )

        def get_entropy_mask(row, df, thresh_pct):
            good_row = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == 'training' "
                "and winMS == @row.winMS and stride == @row.stride"
            )
            res = good_row["results"]
            if len(res) == 0:
                return None
            speed_mask = (
                res.iloc[0]
                .data_helper.fullBehavior["Times"]["speedFilter"]
                .flatten()
                .reshape(-1)[good_row["posIndex_NN"].iloc[0]]
                .flatten()
            )
            if by == "entropy":
                thresh = np.percentile(
                    good_row["entropy"].iloc[0][speed_mask], thresh_pct
                )
                return (row["entropy"] <= thresh).flatten()
            if by == "predLoss":
                thresh = np.percentile(
                    good_row["predLoss"].iloc[0][speed_mask], thresh_pct
                )
                return (row["predLoss"] <= thresh).flatten()
            elif by == "maxp":
                thresh = np.percentile(
                    good_row["maxp"].iloc[0][speed_mask], 100 - thresh_pct
                )
                return (row["maxp"] >= thresh).flatten()

        def get_speed_mask_bayes(row, df):
            with open(
                os.path.join(
                    row["results"].projectPath.experimentPath,
                    "..",
                    bayes_nameExp,
                    "results",
                    str(row["winMS"]),
                    f"bayes_decoding_results_{row['phase']}.pkl",
                ),
                "rb",
            ) as f:
                decoding_results = pickle.load(f)
            speed_mask = decoding_results["speed_mask"].flatten()
            row["phase"]
            res = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == @phase_value "
                "and winMS == @row.winMS and stride == @row.stride"
            )["posIndex_NN"]
            del decoding_results
            return speed_mask[res.iloc[0]].flatten()

        def get_true_train_mask_bayes(row, df):
            with open(
                os.path.join(
                    row["results"].projectPath.experimentPath,
                    "..",
                    bayes_nameExp,
                    "results",
                    str(row["winMS"]),
                    "bayes_decoding_results_training.pkl",
                ),
                "rb",
            ) as f:
                decoding_results = pickle.load(f)
            times = decoding_results["times"].reshape(-1)
            trainEpochs = row["results"].data_helper.fullBehavior["Times"][
                "trainEpochs"
            ]
            del decoding_results
            return inEpochsMask(times, trainEpochs).flatten()

        # --- helper to get true training mask ---
        def get_true_train_mask(row, df):
            res = df.query(
                "mouse_manipe == @row.mouse_manipe and phase == 'training' "
                "and winMS == @row.winMS and stride == @row.stride"
            )["results"]
            if len(res) == 0:
                return None
            train_mask = res.iloc[0].data_helper.fullBehavior["Times"]["trainEpochs"]
            return inEpochsMask(row.timeNN, train_mask).flatten()

        # --- compute median errors ---
        errors = []
        errors_filtered = []
        bayes_errors = []

        # Collect errors
        for (mouse, phase, winMS, stride), group in df.groupby(
            ["mouse_manipe", "phase", "winMS", "stride"]
        ):
            if phase not in phase_list or int(winMS) not in winMS_list:
                continue
            # Build mask
            speed_mask = group.apply(lambda r: get_speed_mask(r, df), axis=1)
            mask = np.array(speed_mask.tolist(), dtype=bool)

            if phase == "training":
                train_mask = group.apply(lambda r: get_true_train_mask(r, df), axis=1)
                mask = mask & np.array(train_mask.tolist(), dtype=bool)

            lin_true = np.array(group["linearTrue"].tolist())[mask]
            lin_pred = np.array(group["linearPred"].tolist())[mask]

            if len(lin_true) > 0:
                if reduce_fn == "mean":
                    median_err = np.mean(np.abs(lin_true - lin_pred))
                elif reduce_fn == "median":
                    median_err = np.median(np.abs(lin_true - lin_pred))
                errors.append([mouse, phase, winMS, stride, median_err])

            if entropy_thresh_pct is not None:
                entropy_mask = group.apply(
                    lambda r: get_entropy_mask(r, df, entropy_thresh_pct), axis=1
                )
                mask = mask & np.array(entropy_mask.tolist(), dtype=bool)
                lin_true_filtered = np.array(group["linearTrue"].tolist())[mask]
                lin_pred_filtered = np.array(group["linearPred"].tolist())[mask]

                if len(lin_true_filtered) > 0:
                    if reduce_fn == "mean":
                        median_err_filtered = np.mean(
                            np.abs(lin_true_filtered - lin_pred_filtered)
                        )
                    elif reduce_fn == "median":
                        median_err_filtered = np.median(
                            np.abs(lin_true_filtered - lin_pred_filtered)
                        )
                    errors_filtered.append(
                        [mouse, phase, winMS, stride, median_err_filtered]
                    )

            if add_bayes:
                # Build mask
                bayes_df["stride"] = np.unique(df["stride"].values)[0]
                speed_mask = group.apply(
                    lambda r: get_speed_mask_bayes(r, bayes_df), axis=1
                )
                mask = np.array(speed_mask.tolist(), dtype=bool)

                if phase == "training":
                    train_mask = group.apply(
                        lambda r: get_true_train_mask_bayes(r, bayes_df), axis=1
                    )
                    mask = mask & np.array(train_mask.tolist(), dtype=bool)
                bayes_pred = np.array(
                    bayes_df[
                        (bayes_df["mouse_manipe"] == mouse)
                        & (bayes_df["phase"] == phase)
                        & (bayes_df["winMS"] == winMS)
                    ]["linearPred"].tolist()
                )[mask]
                bayes_true = np.array(
                    bayes_df[
                        (bayes_df["mouse_manipe"] == mouse)
                        & (bayes_df["phase"] == phase)
                        & (bayes_df["winMS"] == winMS)
                    ]["linearTrue"].tolist()
                )[mask]
                if len(lin_true) > 0:
                    if reduce_fn == "mean":
                        bayes_median_err = np.mean(np.abs(bayes_true - bayes_pred))
                    elif reduce_fn == "median":
                        bayes_median_err = np.median(np.abs(bayes_true - bayes_pred))
                    bayes_errors.append([mouse, phase, winMS, stride, bayes_median_err])

        # Create DataFrames
        err_df = pd.DataFrame(
            errors,
            columns=[
                "mouse_manipe",
                "phase",
                "winMS",
                "stride",
                "median_error" if reduce_fn == "median" else "mean_error",
            ],
        )

        if add_bayes:
            bayes_err_df = pd.DataFrame(
                bayes_errors,
                columns=[
                    "mouse_manipe",
                    "phase",
                    "winMS",
                    "stride",
                    "median_error" if reduce_fn == "median" else "mean_error",
                ],
            )
        if entropy_thresh_pct is not None:
            err_df_filtered = pd.DataFrame(
                errors_filtered,
                columns=[
                    "mouse_manipe",
                    "phase",
                    "winMS",
                    "stride",
                    "median_error_filtered"
                    if reduce_fn == "median"
                    else "mean_error_filtered",
                ],
            )
            err_df = err_df.merge(
                err_df_filtered[
                    [
                        "mouse_manipe",
                        "phase",
                        "winMS",
                        "stride",
                        "median_error_filtered"
                        if reduce_fn == "median"
                        else "mean_error_filtered",
                    ]
                ],
                on=["mouse_manipe", "phase", "winMS", "stride"],
                how="left",
            )

        if ax is None:
            fig, ax = plt.subplots()

        # --- ANN plots ---
        sns.boxplot(
            data=err_df,
            x="phase",
            y="median_error" if reduce_fn == "median" else "mean_error",
            hue="winMS",
            showcaps=False,
            showfliers=False,
            order=phase_list
            if phase_list is not None
            else ["training", "pre", "cond", "post"],
            hue_order=winMS_list if winMS_list is not None else ["36", "108", "252"],
            ax=ax,
            palette=palette,
            boxprops=dict(alpha=alpha),
        )

        ann_strip = sns.stripplot(
            data=err_df,
            x="phase",
            y="median_error" if reduce_fn == "median" else "mean_error",
            hue="winMS",
            dodge=True,
            marker="o",
            linewidth=1,
            edgecolor="k",
            order=phase_list
            if phase_list is not None
            else ["training", "pre", "cond", "post"],
            hue_order=winMS_list if winMS_list is not None else ["36", "108", "252"],
            ax=ax,
            palette=palette,
            alpha=0.7 * alpha,
        )

        # --- Bayesian plots ---
        if add_bayes:
            sns.boxplot(
                data=bayes_err_df,
                x="phase",
                y="median_error" if reduce_fn == "median" else "mean_error",
                hue="winMS",
                showcaps=False,
                showfliers=False,
                order=phase_list
                if phase_list is not None
                else ["training", "pre", "cond", "post"],
                hue_order=winMS_list
                if winMS_list is not None
                else ["36", "108", "252"],
                ax=ax,
                palette="Set1",
                boxprops=dict(alpha=0.3),
            )

            bayes_strip = sns.stripplot(
                data=bayes_err_df,
                x="phase",
                y="median_error" if reduce_fn == "median" else "mean_error",
                hue="winMS",
                dodge=True,
                marker="D",
                linewidth=1,
                edgecolor="k",
                alpha=0.7,
                order=phase_list
                if phase_list is not None
                else ["training", "pre", "cond", "post"],
                hue_order=winMS_list
                if winMS_list is not None
                else ["36", "108", "252"],
                ax=ax,
                palette="Set1",
            )

        # --- Connect points for ANN and Bayes ---
        def connect_points(strip, data_df, color="gray"):
            paths = strip.collections
            x_ticks = (
                phase_list
                if phase_list is not None
                else ["training", "pre", "cond", "post"]
            )
            winMSs = winMS_list if winMS_list is not None else ["36", "108", "252"]

            coords = {}
            for i, (phase, winMS) in enumerate(
                [(s, p) for s in x_ticks for p in winMSs]
            ):
                coll = paths[i]
                offsets = coll.get_offsets()
                coords[(phase, winMS)] = offsets

            # Connect across phases or winMSs
            if len(winMSs) > 1:
                for (mouse, phase, _), sub in data_df.groupby(
                    ["mouse_manipe", "phase", "phase"]
                ):
                    if set(sub["winMS"]) >= set(winMSs):
                        pts = []
                        for _, row in sub.iterrows():
                            phase_val = str(row["phase"])
                            winMS_val = row["winMS"]
                            arr = coords[(phase_val, winMS_val)]
                            idx = np.argmin(
                                np.abs(
                                    arr[:, 1]
                                    - row[
                                        "median_error"
                                        if reduce_fn == "median"
                                        else "mean_error"
                                    ]
                                )
                            )
                            pts.append(arr[idx])
                        if len(pts) == len(winMSs):
                            ax.plot(
                                [p[0] for p in pts],
                                [p[1] for p in pts],
                                color=color,
                                alpha=0.6,
                                linewidth=1,
                            )
            else:
                winMS = winMSs[0]
                for (mouse, phase), sub in data_df.query("winMS == @winMS").groupby(
                    ["mouse_manipe", "phase"]
                ):
                    pts = []
                    for _, row in sub.iterrows():
                        phase_val = str(row["phase"])
                        arr = coords[(phase_val, winMS)]
                        idx = np.argmin(
                            np.abs(
                                arr[:, 1]
                                - row[
                                    "median_error"
                                    if reduce_fn == "median"
                                    else "mean_error"
                                ]
                            )
                        )
                        pts.append(arr[idx])
                    if len(pts) > 1:
                        pts = sorted(pts, key=lambda x: x[0])
                        ax.plot(
                            [p[0] for p in pts],
                            [p[1] for p in pts],
                            color=color,
                            alpha=0.6,
                            linewidth=1,
                        )

        connect_points(ann_strip, err_df, color="gray")
        if add_bayes:
            connect_points(bayes_strip, bayes_err_df, color="blue")

        # --- Outlier labeling (ANN only) ---
        df_winMS = err_df.copy().rename(columns={"mouse_manipe": "mouse"})
        df_metric = df_winMS[
            [
                "phase",
                "mouse",
                "median_error" if reduce_fn == "median" else "mean_error",
            ]
        ].dropna()

        for phase in phase_list:
            vals = df_metric[df_metric["phase"] == phase][
                "median_error" if reduce_fn == "median" else "mean_error"
            ].dropna()
            if vals.empty:
                continue
            fliers = [y for stat in boxplot_stats(vals) for y in stat["fliers"]]
            for outlier in fliers:
                outlier_rows = df_metric[
                    (df_metric["phase"] == phase)
                    & (df_metric["median_error"] == outlier)
                ]
                for _, row in outlier_rows.iterrows():
                    x = phase_list.index(phase)
                    ax.annotate(
                        row["mouse"],
                        xy=(
                            x,
                            row["median_error"]
                            if reduce_fn == "median"
                            else row["mean_error"],
                        ),
                        xytext=(6, 6),
                        textcoords="offset points",
                        fontsize=10,
                        color="red",
                    )

        if chance_level is not None:
            ax.axhline(
                y=chance_level,
                color="black",
                linestyle="--",
                label="Chance Level",
                linewidth=2.5,
            )
        # change ylim to 0.5 at least
        if ax.get_ylim()[1] < 0.5:
            ax.set_ylim(0, max(0.5, 1.15 * ax.get_ylim()[1]))

        ax.set_xlabel("Phase")
        ax.set_ylabel(
            "Median Linear Error" if reduce_fn == "median" else "Mean Linear Error"
        )
        if reduce_fn == "median":
            title = "Median LinError"
        elif reduce_fn == "mean":
            title = "Mean LinError"
        if entropy_thresh_pct is not None:
            title += f" (Filtered by {entropy_thresh_pct}th Percentile {by})"
        if add_bayes:
            title += " (ANN vs Bayes)"
        else:
            title += " (ANN)"
        plt.title(title)
        plt.legend(title="Window Size (ms)")
        plt.tight_layout()
        if folder is not None:
            plt.savefig(
                os.path.join(folder, f"{reduce_fn}_linError_by_phase_and_winMS.png"),
                dpi=150,
            )
            plt.savefig(
                os.path.join(folder, f"{reduce_fn}_linError_by_phase_and_winMS.svg")
            )
        if show:
            plt.show()
        plt.close()

        return err_df

    def get_concatenated_tuning_curves(
        self,
        suffix: str = "_training",
        feature_name: str = "linearTrue",
        idWindow: int = 0,
        use_speed_filter: bool = True,
        count_thresh: Optional[int] = None,
        keep_id_neurons_dict: Optional[dict] = None,
        return_kept_dict: bool = False,
        **kwargs,
    ):
        keep_mice = kwargs.pop("keep_mice", None)
        remove_mice = kwargs.pop("remove_mice", None)
        bin_size = kwargs.pop("bin_size", 0.05)
        mode = kwargs.pop("mode", "closest")

        if keep_mice is not None and remove_mice is not None:
            raise ValueError("Cannot specify both keep_mice and remove_mice.")
        if keep_mice is not None:
            keep_mice = set(
                [
                    str(mouse)
                    for mouse in (
                        keep_mice if isinstance(keep_mice, list) else [keep_mice]
                    )
                ]
            )
        if remove_mice is not None:
            remove_mice = set(
                [
                    str(mouse)
                    for mouse in (
                        remove_mice if isinstance(remove_mice, list) else [remove_mice]
                    )
                ]
            )

        phase = suffix.strip("_") if "_" in suffix else suffix

        if "phase" in self.results_df.index.names:
            phase_df = self.results_df.xs(phase, level="phase")
        else:
            phase_df = self.results_df[self.results_df["phase"] == phase]

        if phase_df.empty:
            print(f"Warning: No data found matching phase '{phase}'.")
            return (
                (np.array([]), np.array([]), np.array([]), {})
                if return_kept_dict
                else (np.array([]), np.array([]), np.array([]))
            )

        manipe = kwargs.pop("manipe", None)
        if manipe is not None:
            if "manipe" in phase_df.index.names:
                phase_df = phase_df.xs(manipe, level="manipe", drop_level=False)
            else:
                phase_df = phase_df[phase_df["manipe"] == manipe]

        spike_datas_list = []
        tuning_curves_list = []
        global_id_neurons = []
        mouse_kept_dict = {}

        # Determine exactly how many spatial bins to expect to safely inject NaNs
        expected_bins = kwargs.get("nb_bins", 50)
        if feature_name != "linearTrue" and feature_name != "linearPred":
            expected_bins = 20  # 2D default usually

        mouse_col = "mouse_name" if "mouse_name" in phase_df.index.names else "mouse"
        groupby_levels = [mouse_col, "manipe"]

        for (mouse, m_grp), group_df in phase_df.groupby(level=groupby_levels):
            mouse_str = str(mouse)

            if keep_mice is not None and mouse_str not in keep_mice:
                continue
            if remove_mice is not None and mouse_str in remove_mice:
                continue

            # --- CRITICAL: If we are matching a template, we MUST honor it ---
            local_keep = None
            expected_n_neurons = 0
            if keep_id_neurons_dict is not None:
                if mouse_str not in keep_id_neurons_dict:
                    continue  # This mouse wasn't in the baseline, safely skip

                global_ids_for_mouse = keep_id_neurons_dict[mouse_str]
                expected_n_neurons = len(global_ids_for_mouse)
                if expected_n_neurons == 0:
                    continue  # This mouse had 0 neurons survive baseline, safely skip

                local_keep = np.array(
                    [int(gid.split("_")[-1]) for gid in global_ids_for_mouse]
                )

            if "winMS" in group_df.index.names:
                try:
                    unique_wins = group_df.index.get_level_values("winMS").unique()
                    row_slice = group_df.xs(unique_wins[idWindow], level="winMS").iloc[
                        0
                    ]
                except IndexError:
                    row_slice = group_df.iloc[0]
            else:
                row_slice = group_df.iloc[0]

            mouse_results = row_slice["results"]

            try:
                mouse_tuning_curves, mouse_id_neurons, mouse_spike_data, _, _ = (
                    _compute_tuning_curves_for_result(
                        mouse_results,
                        suffix=suffix,
                        feature_name=feature_name,
                        idWindow=idWindow,
                        use_speed_filter=use_speed_filter,
                        count_thresh=count_thresh if local_keep is None else None,
                        keep_id_neurons=local_keep,
                        bin_size=bin_size,
                        mode=mode,
                        **kwargs,
                    )
                )
            except Exception as e:
                warn(f"Warning: Tuning curve computation crashed for {mouse_str}: {e}")
                mouse_tuning_curves = None

            # --- THE FIX: Safe NaN Injection for Failed Mice ---
            if (
                mouse_tuning_curves is None
                or np.nansum(mouse_tuning_curves.values) == 0
            ):
                warn(
                    f"Warning: Tuning curves failed or returned empty for {mouse_str}. Injecting NaNs to preserve matrix shape."
                )

                if keep_id_neurons_dict is not None:
                    # If we are strictly matching a template, inject exactly expected_n_neurons NaNs
                    nan_matrix = np.full((expected_n_neurons, expected_bins), np.nan)
                    tuning_curves_list.append(nan_matrix)
                    global_id_neurons.extend(keep_id_neurons_dict[mouse_str])
                    # (Spike data is broken for this mouse, but we don't strictly need it for matrix concats)
                continue

            mouse_spike_data.set_info(
                metadata={
                    "phase": [phase] * len(mouse_spike_data),
                    "mouse": [f"mouse {mouse} | {m_grp}"] * len(mouse_spike_data),
                }
            )

            # Format the global IDs strictly
            global_ids = [f"{mouse_str}_{nid}" for nid in mouse_id_neurons]

            if return_kept_dict:
                mouse_kept_dict[mouse_str] = global_ids

            global_id_neurons.extend(global_ids)
            spike_datas_list.append(mouse_spike_data)
            tuning_curves_list.append(mouse_tuning_curves.values)

        if not tuning_curves_list:
            return (
                (np.array([]), np.array([]), np.array([]), {})
                if return_kept_dict
                else (np.array([]), np.array([]), np.array([]))
            )

        concat = np.concatenate(tuning_curves_list, axis=0)
        id_neurons = np.array(global_id_neurons)

        ordered, sort_map = self.compute_linear_tuning_curves_order(
            lin_place_fields=concat,
            bin_edges=np.linspace(0, 1, concat.shape[1] + 1),
            sort_map=kwargs.pop("sort_map", None),
            list_neurons=kwargs.pop("list_neurons", None),
        )
        if kwargs.pop("plot", True):
            plot_kwargs = kwargs.copy()
            plot_kwargs.pop("normalize")
            self.plot_linear_tuning_curves(
                ordered,
                title=f"LT Curves on {feature_name}\n({phase})",
                normalize=True,
                **plot_kwargs,
            )

        if return_kept_dict:
            return concat, sort_map, id_neurons, mouse_kept_dict
        return concat, sort_map, id_neurons

    def compute_linear_tuning_curves_order(
        self,
        lin_place_fields: List[np.ndarray] | np.ndarray,
        bin_edges: np.ndarray,
        sort_map: Optional[np.ndarray] = None,
        list_neurons: Optional[List[int] | np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Based on the linear tuning curves, compute an ordering of the neurons to plot them in a more interpretable way. If sort_map is provided, use it directly as the order. Otherwise, compute the preferred linear position for each neuron and sort by that. If list_neurons is provided, only keep those neurons in the final order and place fields.

        Args:
            lin_place_fields (list of np.ndarray): List of linear tuning curves for each neuron.
            bin_edges (np.ndarray): Edges of the bins used for the linear tuning curves.
            sort_map (list of int, optional): Predefined order of neuron indices. If None, the order will be computed based on preferred linear positions.
            list_neurons (list of int, optional): List of neuron indices to include in the final order. If None, all neurons will be included.

        Returns:
            ordered_lin_place_fields (np.ndarray): Linear tuning curves ordered according to the computed or provided sort_map.
            linear_pos_argsort (list of int): The order of neuron indices used for sorting.
        """

        if sort_map is None:
            # Call the shared smooth ordering method
            _, linear_pos_argsort = self._get_preferred_positions(
                lin_place_fields, bin_edges
            )
        else:
            linear_pos_argsort = sort_map

        if list_neurons is not None:
            lin_place_fields = np.array(lin_place_fields)[list_neurons]

        ordered_lin_place_fields = np.array(lin_place_fields)[linear_pos_argsort]

        return ordered_lin_place_fields, np.array(linear_pos_argsort)

    def run_comprehensive_onoff_analysis(
        self,
        feature_name: str = "linearTrue",
        around: str = "freezing",
        use_speed_filter: bool = True,
        remove_mice: Optional[List[str]] = None,
        count_thresh: int = 200,
        min_count_thresh: int = 200,
        manipe: Optional[str] = None,
        focus_on: Optional[float] = None,
    ) -> Dict[str, Any]:

        phase_build = "_training"
        phases = ["cond", "post"]
        all_phases = [phase_build] + phases

        print("Extracting baseline tuning curve structures for freezing...")
        concat_base, sort_map_base, id_neurons_base, mouse_kept_dict = (
            self.get_concatenated_tuning_curves(
                suffix=phase_build,
                feature_name=feature_name,
                add_colorbar=False,
                count_thresh=count_thresh,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
                manipe=manipe,
                return_kept_dict=True,
            )
        )
        concat_base, sort_map_base = self.compute_linear_tuning_curves_order(
            concat_base, bin_edges=np.linspace(0, 1, concat_base.shape[1] + 1)
        )

        mouse_peth_registry = {}
        phase = phase_build.strip("_") if "_" in phase_build else phase_build
        phase_df = (
            self.results_df.xs(phase, level="phase")
            if "phase" in self.results_df.index.names
            else self.results_df
        )
        if manipe is not None:
            phase_df = phase_df.xs(manipe, level="manipe", drop_level=False)

        mouse_col = "mouse_name" if "mouse_name" in phase_df.index.names else "mouse"
        groupby_levels = [mouse_col, "manipe"]

        print("Processing freeze modulation metrics on raw count data...")
        global_on_ids = []
        global_off_ids = []
        global_neu_ids = []
        global_nan_ids = []
        global_del_ids = []

        for (mouse, m_grp), group_df in phase_df.groupby(level=groupby_levels):
            mouse_str = str(mouse)

            if remove_mice is not None and mouse_str in remove_mice:
                continue

            local_kept_neurons = mouse_kept_dict.get(mouse_str, np.array([]))
            if len(local_kept_neurons) == 0:
                continue

            row_slice = (
                group_df.xs(
                    group_df.index.get_level_values("winMS").unique()[0], level="winMS"
                ).iloc[0]
                if "winMS" in group_df.index.names
                else group_df.iloc[0]
            )
            mouse_results: Mouse_Results = row_slice["results"]

            if around == "freezing":
                peth_res = mouse_results.compute_freeze_onoff_counts(
                    count_thresh=min_count_thresh
                )
            else:
                peth_res = mouse_results.compute_event_onoff_counts(
                    around=around, count_thresh=min_count_thresh, focus_on=focus_on
                )

            if peth_res is not None:
                mouse_peth_registry[mouse_str] = peth_res

                # FALLBACK IF neuron_ids IS MISSING!
                if "neuron_ids" in peth_res:
                    peth_ids = np.array(peth_res["neuron_ids"])
                else:
                    peth_ids = np.arange(len(peth_res["on_neurons_mask"]))

                local_on = peth_ids[peth_res["on_neurons_mask"]]
                local_off = peth_ids[peth_res["off_neurons_mask"]]
                local_neu = peth_ids[peth_res["uninfluenced_neurons_mask"]]
                local_nan = peth_ids[peth_res["nan_neurons_mask"]]
                local_del = (
                    peth_ids[peth_res["delayed_on_neurons_mask"]]
                    if "delayed_on_neurons_mask" in peth_res
                    else []
                )

                global_on_ids.extend(
                    [
                        f"{mouse_str}_{nid}"
                        for nid in local_on
                        if f"{mouse_str}_{nid}" in local_kept_neurons
                    ]
                )
                global_off_ids.extend(
                    [
                        f"{mouse_str}_{nid}"
                        for nid in local_off
                        if f"{mouse_str}_{nid}" in local_kept_neurons
                    ]
                )
                global_neu_ids.extend(
                    [
                        f"{mouse_str}_{nid}"
                        for nid in local_neu
                        if f"{mouse_str}_{nid}" in local_kept_neurons
                    ]
                )
                global_nan_ids.extend(
                    [
                        f"{mouse_str}_{nid}"
                        for nid in local_nan
                        if f"{mouse_str}_{nid}" in local_kept_neurons
                    ]
                )
                global_del_ids.extend(
                    [
                        f"{mouse_str}_{nid}"
                        for nid in local_del
                        if f"{mouse_str}_{nid}" in local_kept_neurons
                    ]
                )
            else:
                global_nan_ids.extend(local_kept_neurons)

        mask_on = np.isin(id_neurons_base, global_on_ids)
        mask_off = np.isin(id_neurons_base, global_off_ids)
        mask_neu = np.isin(id_neurons_base, global_neu_ids)
        mask_del = np.isin(id_neurons_base, global_del_ids)
        mask_nan = np.isin(id_neurons_base, global_nan_ids)

        tuning_curves_by_phase = {}
        tuning_curves_by_phase_1st = {}
        tuning_curves_by_phase_2nd = {}

        print(f"Extracting spatial patterns for feature target: {feature_name}...")
        for suff in all_phases:
            tc_matrix, _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                feature_name=feature_name,
                add_colorbar=False,
                count_thresh=None,
                keep_id_neurons_dict=mouse_kept_dict,
                sort_map=sort_map_base,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
                manipe=manipe,
            )
            tuning_curves_by_phase[suff] = tc_matrix

            tc_matrix_1st, _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                feature_name=feature_name,
                half="first",
                add_colorbar=False,
                count_thresh=None,
                keep_id_neurons_dict=mouse_kept_dict,
                sort_map=sort_map_base,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
                manipe=manipe,
            )
            tuning_curves_by_phase_1st[suff] = tc_matrix_1st

            tc_matrix_2nd, _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                feature_name=feature_name,
                half="second",
                add_colorbar=False,
                count_thresh=None,
                keep_id_neurons_dict=mouse_kept_dict,
                sort_map=sort_map_base,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
                manipe=manipe,
            )
            tuning_curves_by_phase_2nd[suff] = tc_matrix_2nd

        tuning_curves_on_population = {}
        tuning_curves_off_population = {}
        tuning_curves_uninfluenced_population = {}
        tuning_curves_delayed_population = {}
        tuning_curves_nan_population = {}

        tuning_curves_on_population_1st = {}
        tuning_curves_off_population_1st = {}
        tuning_curves_delayed_population_1st = {}
        tuning_curves_uninfluenced_population_1st = {}

        tuning_curves_on_population_2nd = {}
        tuning_curves_off_population_2nd = {}
        tuning_curves_delayed_population_2nd = {}
        tuning_curves_uninfluenced_population_2nd = {}

        for suff in all_phases:
            tuning_curves_on_population[suff] = tuning_curves_by_phase[suff][mask_on]
            tuning_curves_off_population[suff] = tuning_curves_by_phase[suff][mask_off]
            tuning_curves_uninfluenced_population[suff] = tuning_curves_by_phase[suff][
                mask_neu
            ]
            tuning_curves_delayed_population[suff] = tuning_curves_by_phase[suff][
                mask_del
            ]
            tuning_curves_nan_population[suff] = tuning_curves_by_phase[suff][mask_nan]

            tuning_curves_on_population_1st[suff] = tuning_curves_by_phase_1st[suff][
                mask_on
            ]
            tuning_curves_off_population_1st[suff] = tuning_curves_by_phase_1st[suff][
                mask_off
            ]
            tuning_curves_uninfluenced_population_1st[suff] = (
                tuning_curves_by_phase_1st[suff][mask_neu]
            )
            tuning_curves_delayed_population_1st[suff] = tuning_curves_by_phase_1st[
                suff
            ][mask_del]

            tuning_curves_on_population_2nd[suff] = tuning_curves_by_phase_2nd[suff][
                mask_on
            ]
            tuning_curves_off_population_2nd[suff] = tuning_curves_by_phase_2nd[suff][
                mask_off
            ]
            tuning_curves_uninfluenced_population_2nd[suff] = (
                tuning_curves_by_phase_2nd[suff][mask_neu]
            )
            tuning_curves_delayed_population_2nd[suff] = tuning_curves_by_phase_2nd[
                suff
            ][mask_del]

        print("Pipeline run successfully completed.")
        return {
            "mouse_peths": mouse_peth_registry,
            "id_neurons_true_baseline": id_neurons_base,
            "sort_map_true_baseline": sort_map_base,
            "id_neurons_on": np.array(global_on_ids),
            "id_neurons_off": np.array(global_off_ids),
            "id_neurons_uninfluenced": np.array(global_neu_ids),
            "id_neurons_nan": np.array(global_nan_ids),
            "id_neurons_delayed_on": np.array(global_del_ids),
            "tuning_curves_all_phases": tuning_curves_by_phase,
            "tuning_curves_all_phases_first_half": tuning_curves_by_phase_1st,
            "tuning_curves_all_phases_second_half": tuning_curves_by_phase_2nd,
            "tuning_curves_on_subset": tuning_curves_on_population,
            "tuning_curves_off_subset": tuning_curves_off_population,
            "tuning_curves_uninfluenced_subset": tuning_curves_uninfluenced_population,
            "tuning_curves_nan_subset": tuning_curves_nan_population,
            "tuning_curves_delayed_on_subset": tuning_curves_delayed_population,
            "tuning_curves_on_subset_first_half": tuning_curves_on_population_1st,
            "tuning_curves_off_subset_first_half": tuning_curves_off_population_1st,
            "tuning_curves_uninfluenced_subset_first_half": tuning_curves_uninfluenced_population_1st,
            "tuning_curves_delayed_on_subset_first_half": tuning_curves_delayed_population_1st,
            "tuning_curves_on_subset_second_half": tuning_curves_on_population_2nd,
            "tuning_curves_off_subset_second_half": tuning_curves_off_population_2nd,
            "tuning_curves_uninfluenced_subset_second_half": tuning_curves_uninfluenced_population_2nd,
            "tuning_curves_delayed_on_subset_second_half": tuning_curves_delayed_population_2nd,
        }

    def run_tuning_curve_analysis(
        self,
        feature_name: str = "linearPred",
        use_speed_filter: bool = True,
        remove_mice: Optional[List[str]] = None,
        count_thresh: int = 200,
        path: Optional[str] = None,
    ):
        phase_build = "_training"
        phases = ["cond", "post"]
        all_phases = [phase_build] + phases

        # remove all mouse_name that dont have each of all_phases in the results_df
        if remove_mice is None:
            mice_with_all_phases = set(
                self.results_df.index.get_level_values("mouse_name")
            )
            for phase in all_phases:
                if "_" in phase:
                    phase = phase.split("_")[1]
                mice_with_phase = set(
                    self.results_df.xs(phase, level="phase").index.get_level_values(
                        "mouse_name"
                    )
                )
                mice_with_all_phases.intersection_update(mice_with_phase)
            remove_mice = list(
                set(self.results_df.index.get_level_values("mouse_name"))
                - mice_with_all_phases
            )
            if remove_mice:
                print(
                    f"Removing mice that do not have all phases {all_phases}: {remove_mice}"
                )

        fig, axs = plt.subplots(
            2, len(phases) + 1, figsize=(14, 10), sharex=True, sharey=True
        )

        # Initializing containers for continuous blocks instead of odd/even
        raw_true, raw_true_1st, raw_true_2nd = dict(), dict(), dict()
        raw_pred, raw_pred_1st, raw_pred_2nd = dict(), dict(), dict()

        # 1. Primary initialization to establish fixed mapping criteria
        unordered_true_training, sort_map, id_neurons = (
            self.get_concatenated_tuning_curves(
                suffix=phase_build,
                add_colorbar=False,
                count_thresh=count_thresh,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
            )
        )
        _, sort_map = self.compute_linear_tuning_curves_order(
            lin_place_fields=unordered_true_training,
            bin_edges=np.linspace(0, 1, unordered_true_training.shape[1] + 1),
        )

        # 2. Extract structured block components across experimental conditions
        for suff in all_phases:
            print(f"Extracting Chronological Blocks for phase: {suff}...")

            # Ground Truth Blocks
            raw_true[suff], _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                add_colorbar=False,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
            )
            raw_true_1st[suff], _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                half="first",
                add_colorbar=False,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
            )
            raw_true_2nd[suff], _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                half="second",
                add_colorbar=False,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
            )

            # Model Predictions Blocks
            raw_pred[suff], _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                feature_name=feature_name,
                add_colorbar=False,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
            )
            raw_pred_1st[suff], _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                feature_name=feature_name,
                half="first",
                add_colorbar=False,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
            )
            raw_pred_2nd[suff], _, _ = self.get_concatenated_tuning_curves(
                suffix=suff,
                feature_name=feature_name,
                half="second",
                add_colorbar=False,
                plot=False,
                remove_mice=remove_mice,
                use_speed_filter=use_speed_filter,
            )

        # 3. Clean, coordinate alignment mapping across blocks
        concat_true, concat_true_1st, concat_true_2nd = dict(), dict(), dict()
        concat_pred, concat_pred_1st, concat_pred_2nd = dict(), dict(), dict()

        for i, suff in enumerate(all_phases):
            concat_true[suff] = raw_true[suff][id_neurons][sort_map]
            concat_true_1st[suff] = raw_true_1st[suff][id_neurons][sort_map]
            concat_true_2nd[suff] = raw_true_2nd[suff][id_neurons][sort_map]

            concat_pred[suff] = raw_pred[suff][id_neurons][sort_map]
            concat_pred_1st[suff] = raw_pred_1st[suff][id_neurons][sort_map]
            concat_pred_2nd[suff] = raw_pred_2nd[suff][id_neurons][sort_map]

            axs[0, i].imshow(
                self.normalize_tuning_curves(concat_true[suff]),
                aspect="auto",
                cmap="cmc.batlow",
            )
            axs[1, i].imshow(
                self.normalize_tuning_curves(concat_pred[suff]),
                aspect="auto",
                cmap="cmc.batlow",
            )

            for ax in [axs[0, i], axs[1, i]]:
                plt.setp(
                    ax.get_xticklabels(),
                    rotation=45,
                    ha="right",
                    rotation_mode="anchor",
                )
                ax.set_xlabel("Linear Position")

        # 4. Packaging the fully structured data dictionary for statistics
        analysis_data = {
            "true": concat_true,
            "true_first_half": concat_true_1st,
            "true_second_half": concat_true_2nd,
            "pred": concat_pred,
            "pred_first_half": concat_pred_1st,
            "pred_second_half": concat_pred_2nd,
        }

        fig.suptitle(f"Tuning Curves Half-Split Control Maps ({feature_name})")
        fig.tight_layout()
        if path is not None:
            fig.savefig(os.path.join(path, f"tc_{feature_name}_halfsplit.png"))
            fig.savefig(os.path.join(path, f"tc_{feature_name}_halfsplit.svg"))
        plt.show()

        return analysis_data

    def compute_all_chance_levels(
        self, use_speed_filter: bool = True, num_shuffles: int = 5, redo: bool = False
    ):
        """
        Computes 1D and 2D chance levels for EVERY row/mouse simultaneously.
        Returns a clean DataFrame with the calculated chance values to join back.
        """

        if (
            all(
                col in self.results_df.columns
                for col in [
                    "chance_mean_1d",
                    "chance_median_1d",
                    "chance_mean_2d",
                    "chance_median_2d",
                ]
            )
            and not redo
        ):
            print("Chance levels already computed. Skipping recalculation.")
            return self.results_df
        flat_df = self.results_df.reset_index()

        # 1. Define grouping keys to map rows back to their training baseline
        group_keys = ["nameExp", "mouse_name", "manipe", "winMS"]
        group_keys = [k if k in flat_df.columns else "mouse" for k in group_keys]

        # 2. Build a high-speed lookup dictionary for the training coordinates
        training_rows = flat_df[flat_df["phase"] == "training"]
        train_pool_lookup = {}

        for _, t_row in training_rows.iterrows():
            m_key = tuple(t_row[k] for k in group_keys)
            t_pos = t_row["featureTrue"]

            if t_pos is not None and isinstance(t_pos, np.ndarray):
                t_pos_2d = t_pos[:, :2]
                # Apply speed mask if it exists
                if (
                    use_speed_filter
                    and "speedMask" in t_row
                    and t_row["speedMask"] is not None
                ):
                    s_mask = np.array(t_row["speedMask"]).astype(bool)
                    t_pos_2d = t_pos_2d[s_mask]

                # Drop NaNs so they don't corrupt the random pool
                t_pos_2d = t_pos_2d[~np.isnan(t_pos_2d).any(axis=1)]
                train_pool_lookup[m_key] = t_pos_2d

        # 3. Storage for our fast calculation
        chance_results = []
        res_obj: Mouse_Results = self.results_df["results"].iloc[
            0
        ]  # Grab reference for l_function

        # 4. Process every row using vectorized NumPy arrays
        for idx, row in flat_df.iterrows():
            m_key = tuple(row[k] for k in group_keys)

            # Default fallbacks if data is missing
            row_res = {
                "chance_mean_1d": np.nan,
                "chance_median_1d": np.nan,
                "chance_mean_2d": np.nan,
                "chance_median_2d": np.nan,
            }

            if row["featureTrue"] is not None and m_key in train_pool_lookup:
                training_pool = train_pool_lookup[m_key]
                pool_size = training_pool.shape[0]
                full_len = row["featureTrue"].shape[0]

                if pool_size > 0 and full_len > 0:
                    # --- Vectorized Sampling Grid ---
                    # Generate a 2D matrix of random indices (40 shuffles x timeline length)
                    rand_idx = np.random.randint(
                        0, pool_size, size=(num_shuffles, full_len)
                    )
                    random_positions = training_pool[
                        rand_idx
                    ]  # Shape: (40, full_len, 2)

                    # --- 2D Euclidean Error Calculation ---
                    true_pos_2d = row["featureTrue"][:, :2]
                    # Subtract and compute norm across all 40 shuffles at the exact same time
                    errors_2d_shuffled = np.linalg.norm(
                        true_pos_2d - random_positions, axis=2
                    )  # Shape: (40, full_len)

                    row_res["chance_mean_2d"] = np.nanmean(
                        np.nanmean(errors_2d_shuffled, axis=1)
                    )
                    row_res["chance_median_2d"] = np.nanmean(
                        np.nanmedian(errors_2d_shuffled, axis=1)
                    )

                    # --- 1D Linear Error Calculation ---
                    if row["linearTrue"] is not None:
                        # Flatten the 3D random matrix to 2D to run the spatial function efficiently
                        flat_rand = random_positions.reshape(-1, 2)
                        flat_lin_rand = res_obj.l_function(flat_rand)[1]

                        # Unpack back to (40, full_len)
                        lin_random = flat_lin_rand.reshape(num_shuffles, full_len)
                        errors_lin_shuffled = np.abs(row["linearTrue"] - lin_random)

                        row_res["chance_mean_1d"] = np.nanmean(
                            np.nanmean(errors_lin_shuffled, axis=1)
                        )
                        row_res["chance_median_1d"] = np.nanmean(
                            np.nanmedian(errors_lin_shuffled, axis=1)
                        )

            chance_results.append(row_res)

        # 5. Convert results to columns and assign them directly back to the DataFrame
        chance_df = pd.DataFrame(chance_results, index=self.results_df.index)

        for col in chance_df.columns:
            self.results_df[col] = chance_df[col]

        print("Mice-individualized chance levels successfully attached!")
        return self.results_df

    def compute_chance_level(
        self, phase: str, use_speed_filter: bool = True, dim: int = 1
    ):
        res_obj: Mouse_Results = self.results_df["results"].iloc[0]

        # 1. Get the target phase timeline interval mask
        # get_epoch_interval returns a tuple: (epoch_data, phase_mask)
        _, phase_mask = res_obj.get_epoch_interval(phase)
        phase_mask = phase_mask.astype(bool)

        # Slice the ground truth position to match just this phase's total duration
        true_position_unfiltered = res_obj.DataHelper.positions[:, :2][phase_mask]
        true_position_unfiltered = true_position_unfiltered[
            ~np.isnan(true_position_unfiltered).any(axis=1)
        ]
        full_len = true_position_unfiltered.shape[0]

        # 2. Isolate your universal "Training Distribution" pool (from the training mask)
        train_mask = res_obj.trainMask.astype(bool)
        if use_speed_filter:
            speed_mask = res_obj.fullBehavior["Times"]["speedFilter"]
            combined_train_mask = speed_mask & train_mask
        else:
            combined_train_mask = train_mask

        training_pool = res_obj.DataHelper.positions[:, :2][combined_train_mask]
        training_pool = training_pool[~np.isnan(training_pool).any(axis=1)]

        # 3. Handle base true dimensions for this phase
        if dim == 1:
            lin_true = res_obj.l_function(true_position_unfiltered)[1]
        elif dim != 2:
            raise ValueError("dim must be 1 or 2")

        chance_level_mean = []
        chance_level_median = []

        # 4. Monte Carlo sampling from the training pool to match this phase's length
        for _ in range(10):
            random_indices = np.random.choice(
                training_pool.shape[0], size=full_len, replace=True
            )
            random_position = training_pool[random_indices]

            if dim == 1:
                lin_random = res_obj.l_function(random_position)[1]
                error_lin = np.abs(lin_true - lin_random)
                chance_level_mean.append(np.nanmean(error_lin))
                chance_level_median.append(np.nanmedian(error_lin))

            elif dim == 2:
                error_2d = np.linalg.norm(
                    true_position_unfiltered - random_position, axis=1
                )
                chance_level_mean.append(np.nanmean(error_2d))
                chance_level_median.append(np.nanmedian(error_2d))

        # 5. Calculate means and standard deviations across shuffles for plotting spans
        return (
            np.mean(chance_level_mean),
            np.mean(chance_level_median),
            np.std(chance_level_mean),
            np.std(chance_level_median),
        )

    def plot_error_barplot(
        self,
        winMS: int,
        dim: int = 1,
        use_speed_filter: bool = True,
        path: Optional[str] = None,
        reduce="mean",
        metric="entropy",
        direction="below",
        thresh=0.65,
        split_by: Optional[str] = None,
        redo: bool = False,
        interactive: bool = False,
    ):
        from itertools import combinations

        from scipy.stats import wilcoxon
        from statannotations.Annotator import Annotator

        phase_order = ["training", "pre", "cond", "post"]

        reduce_func = getattr(np, f"nan{reduce}")

        def safe_reduce(arr):
            if arr.size == 0 or np.all(np.isnan(arr)):
                return np.nan
            return reduce_func(arr)

        def compute_row_metrics(row):
            # 1. Compute Model Prediction Errors
            p_loss = np.array(row[metric])
            if dim == 1:
                l_pred = np.array(row["linearPred"])
                l_true = np.array(row["linearTrue"])
                error = np.abs(l_pred - l_true)
            elif dim == 2:
                p_pred = np.array(row["featurePred"][:, :2])
                p_true = np.array(row["featureTrue"][:, :2])
                error = np.linalg.norm(p_pred - p_true, axis=1)
            else:
                warn("dim should be 1 or 2, will try with more")
                p_pred = np.array(row["featurePred"][:, :dim])
                p_true = np.array(row["featureTrue"][:, :dim])
                error = np.linalg.norm(p_pred - p_true, axis=1)

            loss_mask = p_loss >= thresh if direction == "above" else p_loss <= thresh
            if loss_mask.size > 0 and (loss_mask.sum() / loss_mask.shape[0] < 0.1):
                warn(
                    f"Less than 10% of the data points are {direction} the threshold {thresh} for mouse {row['results'].mouse_name}. "
                    "This might lead to unreliable statistics. Do you need the threshold to be lower or higher?"
                )
            if use_speed_filter:
                s_mask = np.array(row["speedMask"]).astype(bool)
                err_unfiltered = safe_reduce(error[s_mask])
                err_filtered = safe_reduce(error[s_mask & loss_mask])
            else:
                err_unfiltered = safe_reduce(error)
                err_filtered = safe_reduce(error[loss_mask])

            return err_unfiltered, err_filtered

        def get_valid_paired_stats(df_sub, candidate_pairs):
            """
            Aligns data by mouse_name for each candidate pair, drops mice missing
            either condition, and computes paired Wilcoxon p-values on comparable mice.
            """
            pivoted = df_sub.pivot_table(
                index="mouse_name",
                columns=["phase", hue_col],
                values=value_name,
                aggfunc="first",
                observed=False,
            )
            valid_pairs = []
            pvalues = []

            for pair in candidate_pairs:
                col1, col2 = pair
                if col1 not in pivoted.columns or col2 not in pivoted.columns:
                    continue

                # Keep only mice that have non-NaN values for BOTH conditions in this pair
                paired_df = pivoted[[col1, col2]].dropna()
                if len(paired_df) < 2:
                    continue

                diffs = paired_df[col1] - paired_df[col2]
                if np.all(diffs == 0):
                    pval = 1.0
                else:
                    try:
                        _, pval = wilcoxon(paired_df[col1], paired_df[col2])
                    except ValueError:
                        continue

                valid_pairs.append(pair)
                pvalues.append(pval)

            return valid_pairs, pvalues

        # Apply the function and split results into the dynamic columns
        result_cols = [
            f"computed_{reduce}_error_{thresh}_{dim}d",
            f"computed_{reduce}_error_filtered_{thresh}_{dim}d",
        ]

        if any(res not in self.results_df.columns for res in result_cols) or redo:
            self.results_df[result_cols] = self.results_df.apply(
                compute_row_metrics, axis=1, result_type="expand"
            )

        result_cols.append(f"chance_{reduce}_{dim}d")

        prefix = "Mean" if reduce == "mean" else "Median"
        value_name = (
            f"{prefix} Linear Error" if dim == 1 else f"{prefix} Euclidean Error"
        )
        hue_col = f"Error Type {dim}d"

        # Keep split_by column in dataframe if it exists
        id_vars = ["mouse_name", "phase", "winMS"]
        if split_by and (
            split_by in self.results_df.columns
            or split_by in self.results_df.index.names
        ):
            id_vars.append(split_by)

        to_plot = pd.melt(
            self.results_df.xs(winMS, level="winMS", drop_level=False)
            .query("phase != 'full_pre'")
            .reset_index(),
            id_vars=id_vars,
            value_vars=result_cols,
            var_name=hue_col,
            value_name=value_name,
        ).copy()

        # Enforce categorical ordering
        to_plot["phase"] = pd.Categorical(
            to_plot["phase"], categories=phase_order, ordered=True
        )
        to_plot = to_plot.sort_values(["mouse_name", "phase", hue_col]).reset_index(
            drop=True
        )

        # ---------------------------------------------------------
        # Interactive Mode (Plotly)
        # ---------------------------------------------------------
        if interactive:
            import plotly.express as px

            facet_col = split_by if (split_by and split_by in to_plot.columns) else None

            fig = px.bar(
                to_plot,
                x="phase",
                y=value_name,
                color=hue_col,
                facet_col=facet_col,
                barmode="group",
                category_orders={"phase": phase_order, hue_col: result_cols},
                color_discrete_sequence=px.colors.qualitative.Set2,
                opacity=0.35,
            )

            strip_fig = px.strip(
                to_plot,
                x="phase",
                y=value_name,
                color=hue_col,
                facet_col=facet_col,
                hover_name="mouse_name",
                hover_data={
                    "mouse_name": True,
                    "phase": True,
                    value_name: ":.3f",
                    hue_col: True,
                },
                category_orders={"phase": phase_order, hue_col: result_cols},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )

            for trace in strip_fig.data:
                trace.showlegend = False
                trace.marker.update(
                    size=8, line=dict(width=1, color="black"), opacity=0.8
                )
                fig.add_trace(trace)

            y_min = to_plot[value_name].min()
            y_max = to_plot[value_name].max()
            yrange = [y_min - 0.1 * abs(y_min), y_max + 0.1 * abs(y_max)]
            fig.update_yaxes(range=yrange)

            fig.update_layout(
                title=f"{value_name} by Phase (winMS={winMS})",
                template="plotly_white",
                legend_title_text=hue_col,
                hovermode="closest",
            )

            if path is not None:
                split_suffix = f"_split_by_{split_by}" if split_by else ""
                filename_base = f"boxplot_{reduce}_lin_error_{thresh}_speed_{use_speed_filter}{split_suffix}_{winMS}_{dim}d"
                fig.write_html(os.path.join(path, f"{filename_base}.html"))

            fig.show()
            return to_plot

        # ---------------------------------------------------------
        # Static Mode (Matplotlib / Seaborn)
        # ---------------------------------------------------------
        if split_by and split_by in to_plot.columns:
            unique_splits = sorted(to_plot[split_by].dropna().unique())
            n_splits = len(unique_splits)
            fig, axes = plt.subplots(
                1, n_splits, figsize=(6 * n_splits, 9), sharey=True
            )
            if n_splits == 1:
                axes = [axes]
        else:
            unique_splits = [None]
            n_splits = 1
            fig, ax = plt.subplots(figsize=(16, 9))
            axes = [ax]

        for idx, split_val in enumerate(unique_splits):
            ax = axes[idx]

            if split_val is not None:
                sub_data = to_plot[to_plot[split_by] == split_val].copy()
                n_mice = sub_data["mouse_name"].nunique()
                ax.set_title(
                    f"{split_by}: {split_val} (n={n_mice} mice)",
                    fontsize=14,
                    fontweight="bold",
                )
            else:
                sub_data = to_plot.copy()

            if sub_data.empty:
                continue

            # Plot main Barplot
            sns.barplot(
                data=sub_data,
                x="phase",
                y=value_name,
                hue=hue_col,
                hue_order=result_cols,
                palette="Set2",
                order=phase_order,
                ax=ax,
            )

            # Superimpose Stripplot
            sns.stripplot(
                data=sub_data,
                x="phase",
                y=value_name,
                hue=hue_col,
                hue_order=result_cols,
                palette="Set2",
                order=phase_order,
                dodge=True,
                edgecolor="black",
                linewidth=1,
                alpha=0.7,
                ax=ax,
                marker="o",
                size=10,
            )

            # ---------------------------------------------------------
            # Statistical Annotations per subplot (Pairwise-aligned by mouse)
            # ---------------------------------------------------------
            # 1. Within each phase: error vs filtered error
            candidate_pairs = [
                ((phase, result_cols[0]), (phase, result_cols[1]))
                for phase in phase_order
            ]

            # 2. If no split_by, also compare errors across phases
            if split_val is None:
                for err_col in result_cols[:2]:
                    for p1, p2 in combinations(phase_order, 2):
                        candidate_pairs.append(((p1, err_col), (p2, err_col)))

            valid_pairs, pvalues = get_valid_paired_stats(sub_data, candidate_pairs)

            if valid_pairs:
                try:
                    annotator = Annotator(
                        ax,
                        valid_pairs,
                        data=sub_data,
                        x="phase",
                        y=value_name,
                        hue=hue_col,
                        order=phase_order,
                        hue_order=result_cols,
                    )
                    annotator.configure(text_format="star", loc="inside", verbose=False)
                    annotator.set_pvalues_and_annotate(pvalues)
                except Exception as e:
                    print(f"Skipping stats annotation for {split_val}: {e}")

            connect_points(
                ax=ax,
                df=sub_data,
                x_col="phase",
                y_col=value_name,
                hue_col=hue_col,
                id_col="mouse_name",
                x_order=phase_order,
            )

            if idx > 0:
                ax.set_ylabel("")

            if ax.get_legend():
                ax.get_legend().remove()

        all_handles, all_labels = axes[-1].get_legend_handles_labels()
        unique_labels, unique_handles = [], []
        for handle, label in zip(all_handles, all_labels):
            if label not in unique_labels:
                unique_labels.append(label)
                unique_handles.append(handle)

        fig.legend(
            handles=unique_handles,
            labels=unique_labels,
            loc="upper left",
            bbox_to_anchor=(0.98, 0.95),
        )

        fig.tight_layout()

        if path is not None:
            split_suffix = f"_split_by_{split_by}" if split_by else ""
            filename_base = f"boxplot_{reduce}_lin_error_{thresh}_speed_{use_speed_filter}{split_suffix}_{winMS}_{dim}d"

            fig.savefig(
                os.path.join(path, f"{filename_base}.png"), dpi=300, bbox_inches="tight"
            )
            fig.savefig(os.path.join(path, f"{filename_base}.svg"), bbox_inches="tight")

        plt.show()
        return to_plot

    def compute_zone_classification_metrics(
        self, winMS: int, shock_threshold: float = 0.15, use_speed_filter: bool = True
    ):
        """Computes true vs. predicted zone classification metrics across all mice

        and phases, now including Balanced Accuracy and F1-Score.
        """
        # Filter for the specific window size
        df_subset = self.results_df.xs(winMS, level="winMS", drop_level=False).copy()

        classification_results = []

        for idx, row in df_subset.iterrows():
            mouse_name = idx[1]
            phase = idx[3]

            # Extract time-series arrays
            y_true_lin = np.array(row["linearTrue"])
            y_pred_lin = np.array(row["linearPred"])

            # Drop nan values if any exist in the alignment
            valid_mask = ~np.isnan(y_true_lin) & ~np.isnan(y_pred_lin)

            if use_speed_filter:
                speedMask = np.array(row["speedMask"])
                valid_mask &= speedMask

            if not np.any(valid_mask):
                continue

            y_true_lin = y_true_lin[valid_mask]
            y_pred_lin = y_pred_lin[valid_mask]

            # Determine binary states (In Shock Zone vs Not In Shock Zone)
            is_in_shock_true = y_true_lin <= shock_threshold
            is_in_shock_pred = y_pred_lin <= shock_threshold

            # --- Standard Metrics ---
            acc = accuracy_score(is_in_shock_true, is_in_shock_pred)
            class_error = 1.0 - acc

            # --- New Robust Metrics ---
            # Balanced Accuracy handles class imbalance by averaging recall on both classes
            balanced_acc = balanced_accuracy_score(is_in_shock_true, is_in_shock_pred)

            # F1-score is the harmonic mean of precision and recall (specifically for the Shock Zone class)
            f1 = f1_score(
                is_in_shock_true, is_in_shock_pred, pos_label=True, zero_division=0
            )

            # Confusion matrix elements for rates
            cm = confusion_matrix(
                is_in_shock_true, is_in_shock_pred, labels=[False, True]
            )
            tn, fp, fn, tp = cm.ravel()

            false_alarm_rate = fp / (tn + fp) if (tn + fp) > 0 else np.nan
            miss_rate = fn / (tp + fn) if (tp + fn) > 0 else np.nan

            classification_results.append(
                {
                    "mouse_name": mouse_name,
                    "phase": phase,
                    "winMS": winMS,
                    "classification_error": class_error,
                    "balanced_accuracy": balanced_acc,
                    "f1_score": f1,
                    "false_alarm_rate": false_alarm_rate,
                    "miss_rate": miss_rate,
                    "total_timepoints": len(y_true_lin),
                }
            )

        return pd.DataFrame(classification_results)

    def plot_classification_error_barplot(self, winMS: int, path: Optional[str] = None):
        """Plots the overall classification error alongside false alarm and miss rates

        per phase per mouse.
        """
        from neuroencoders.importData.gui_elements import connect_points

        phase_order = ["training", "pre", "cond", "post"]

        # 1. Compute the metrics dataframe using the previously defined method
        metrics_df = self.compute_zone_classification_metrics(winMS=winMS)

        if metrics_df.empty:
            print(f"No valid data found for winMS={winMS}")
            return

        # 2. Melt the dataframe to make it seaborn-friendly
        # We want to compare overall error, false alarms, and missed detections side-by-side
        # 2. Melt the dataframe to include the new metrics
        value_vars = ["classification_error", "balanced_accuracy", "f1_score"]
        to_plot = pd.melt(
            metrics_df.query("phase != 'full_pre'"),
            id_vars=["mouse_name", "phase", "winMS"],
            value_vars=value_vars,
            var_name="Metric Type",
            value_name="Rate (0-1)",
        )

        # Clean up metric names for the legend
        metric_labels = {
            "classification_error": "Total Classification Error",
            "balanced_accuracy": "Balanced Accuracy",
            "f1_score": "F1-Score (Shock Zone)",
        }
        to_plot["Metric Type"] = to_plot["Metric Type"].map(metric_labels)

        # 3. Setup the plotting canvas
        fig, ax = plt.subplots(figsize=(16, 9))

        # Base barplot showing the mean performance per phase
        sns.barplot(
            data=to_plot,
            x="phase",
            y="Rate (0-1)",
            hue="Metric Type",
            palette="Set2",
            order=phase_order,
            ax=ax,
            edgecolor="black",
            linewidth=1,
        )

        # Overlay individual mouse points (stripplot) to see variance
        sns.stripplot(
            data=to_plot,
            x="phase",
            y="Rate (0-1)",
            hue="Metric Type",
            palette="Set2",
            order=phase_order,
            dodge=True,
            edgecolor="black",
            linewidth=1,
            alpha=0.7,
            ax=ax,
            marker="o",
            size=10,
            legend=False,  # Avoid duplicating legend items from stripplot
        )

        # Connect individual mice paths across phases for each distinct metric type
        connect_points(
            ax=ax,
            df=to_plot,
            x_col="phase",
            y_col="Rate (0-1)",
            hue_col="Metric Type",
            id_col="mouse_name",
            x_order=phase_order,
        )

        # 4. Refine Aesthetics and Labels
        ax.set_title(
            f"Zone Classification Performance (Window: {winMS}ms)",
            fontsize=16,
            fontweight="bold",
            pad=15,
        )
        ax.set_ylabel("Rate (Proportion of Frames)", fontsize=14)
        ax.set_xlabel("Experimental Phase", fontsize=14)
        ax.set_ylim(-0.05, 1.05)  # Error rates are strictly bounded between 0 and 1

        # De-duplicate and position the legend cleanly outside the plot frame
        all_handles, all_labels = ax.get_legend_handles_labels()
        unique_labels = []
        unique_handles = []
        for handle, label in zip(all_handles, all_labels):
            if label not in unique_labels:
                unique_labels.append(label)
                unique_handles.append(handle)

        # fig.legend(
        #     handles=unique_handles,
        #     labels=unique_labels,
        #     loc="upper left",
        #     bbox_to_anchor=(0.95, 0.95),
        #     title="Performance Metrics",
        # )

        fig.tight_layout()

        # 5. Save functionality
        if path is not None:
            os.makedirs(path, exist_ok=True)
            base_filename = f"classification_error_summary_{winMS}"
            fig.savefig(
                os.path.join(path, f"{base_filename}.png"),
                dpi=300,
            )
            fig.savefig(os.path.join(path, f"{base_filename}.svg"))

        plt.show()

    def compute_error_vs_distance_to_boundary(
        self,
        winMS: int,
        shock_threshold: float = 0.15,
        n_bins: int = 10,
        use_speed_filter: bool = True,
        manipe: Optional[str] = None,
    ):
        df_subset = self.results_df.xs(winMS, level="winMS", drop_level=False).copy()
        if manipe is not None:
            df_subset = df_subset[df_subset.index.get_level_values("manipe") == manipe]

        all_frames = []

        for idx, row in df_subset.iterrows():
            mouse_name = idx[1]
            phase = idx[3]

            y_true = np.array(row["linearTrue"])
            y_pred = np.array(row["linearPred"])

            valid_mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
            if use_speed_filter:
                valid_mask &= np.array(row["speedMask"])

            if not np.any(valid_mask):
                continue

            y_true = y_true[valid_mask]
            y_pred = y_pred[valid_mask]

            is_in_shock_true = y_true <= shock_threshold
            is_in_shock_pred = y_pred <= shock_threshold

            # Empirical shuffled baseline (breaks temporal/spatial coupling)
            is_in_shock_shuffled = np.random.permutation(is_in_shock_pred)

            df_mouse_frames = pd.DataFrame(
                {
                    "mouse_name": mouse_name,
                    "phase": phase,
                    "distance_to_boundary": y_true,
                    "is_misclassified": (is_in_shock_true != is_in_shock_pred).astype(
                        int
                    ),
                    "chance_error": (is_in_shock_true != is_in_shock_shuffled).astype(
                        int
                    ),
                }
            )
            all_frames.append(df_mouse_frames)

        if not all_frames:
            return pd.DataFrame()

        total_frame_df = pd.concat(all_frames, ignore_index=True)

        max_dist = total_frame_df["distance_to_boundary"].max()
        bin_edges = np.linspace(0, max_dist, n_bins + 1)
        bin_labels = [
            round((bin_edges[i] + bin_edges[i + 1]) / 2, 3) for i in range(n_bins)
        ]

        total_frame_df["Distance Bin Center"] = pd.cut(
            total_frame_df["distance_to_boundary"],
            bins=bin_edges,
            labels=bin_labels,
            include_lowest=True,
        )

        binned_results = (
            total_frame_df.groupby(
                ["mouse_name", "phase", "Distance Bin Center"], observed=False
            )[["is_misclassified", "chance_error"]]
            .mean()
            .reset_index()
        )

        binned_results.rename(
            columns={
                "is_misclassified": "Classification Error Rate",
                "chance_error": "Chance Error Rate",
            },
            inplace=True,
        )
        return binned_results

    def plot_error_vs_distance(
        self,
        winMS: int,
        shock_threshold: float = 0.15,
        n_bins: int = 45,
        use_speed_filter: bool = True,
        path: Optional[str] = None,
        manipe: Optional[str] = None,
    ):
        """
        Plots a line plot tracking how binary classification error rates drop
        as the animal moves further away from the shock decision boundary.
        """
        phase_order = ["training", "pre", "cond", "post"]

        # 1. Gather the binned data
        plot_df = self.compute_error_vs_distance_to_boundary(
            winMS=winMS,
            shock_threshold=shock_threshold,
            n_bins=n_bins,
            use_speed_filter=use_speed_filter,
            manipe=manipe,
        )

        if plot_df.empty:
            print("No valid tracking data found to compute distance relationships.")
            return

        # Filter out any auxiliary phases you don't track
        plot_df = plot_df[plot_df["phase"].isin(phase_order)].copy()

        # Ensure categorical order for distance bins on the X-axis
        plot_df["Distance Bin Center"] = pd.to_numeric(plot_df["Distance Bin Center"])

        fig, ax = plt.subplots(figsize=(12, 7))

        # 2. Draw lines with error bands across experimental phases
        # Using lineplot will aggregate across mice automatically and show confidence intervals
        sns.lineplot(
            data=plot_df,
            x="Distance Bin Center",
            y="Classification Error Rate",
            hue="phase",
            hue_order=phase_order,
            palette="Set2",
            marker="o",
            markersize=8,
            linewidth=2.5,
            ax=ax,
        )

        # 3. Aesthetics
        ax.set_title(
            f"Classification Error Rate (is in shock zone?) vs. Distance to Shock Boundary (Window: {winMS}ms {'manipe: ' + manipe if manipe else ''})",
            fontsize=14,
            fontweight="bold",
            pad=15,
        )
        ax.set_xlabel(
            "Position in the maze",
            fontsize=12,
        )
        ax.set_ylabel("Classification Error Rate (Proportion)", fontsize=12)

        sns.lineplot(
            data=plot_df,
            x="Distance Bin Center",
            y="Chance Error Rate",
            color="black",
            linestyle="--",
            label="Shuffled Chance",
            ax=ax,
        )
        ax.axvline(
            shock_threshold,
            linestyle="--",
            color="red",
            alpha=0.5,
            label="Shock Boundary",
        )
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(-0.02, 1.02)

        ax.legend(
            title="Experimental Phase",
            frameon=True,
            facecolor="white",
            edgecolor="none",
        )
        fig.tight_layout()

        # 4. Save Options
        if path is not None:
            os.makedirs(path, exist_ok=True)
            fig.savefig(
                os.path.join(path, f"error_vs_boundary_distance_{winMS}.png"), dpi=300
            )
            fig.savefig(os.path.join(path, f"error_vs_boundary_distance_{winMS}.svg"))

        plt.show()

    def _compute_spatial_overprediction(
        self,
        winMS: int,
        during: str,
        compute_type: str,
        input_type="2d",
        debug=False,
        phase="cond",
        which="ann",
    ):
        # Data collection list
        rows = []
        bins = 30

        if which == "ann":
            if input_type.lower() == "2d":
                results_attr = "resultsNN_phase"
            elif input_type.lower() == "logits":
                results_attr = "resultsNN_phase_pkl"
            else:
                raise ValueError("Invalid input_type. Use '2d' or 'logits'.")

        elif which == "bayes":
            if input_type.lower() == "2d":
                results_attr = "resultsBayes_phase"
            elif input_type.lower() == "logits":
                raise ValueError(
                    "Bayesian results are not compatible with logits input. Use '2d' instead."
                )
        else:
            raise ValueError("Invalid 'which' parameter. Use 'ann' or 'bayes'.")

        # Loop through your existing dataframe structure
        for (mouse_manipe, manipe), df in self.results_df.xs(
            (winMS, phase), level=("winMS", "phase")
        ).groupby(by=["mouse_name", "manipe"]):
            results = df.iloc[0].results
            idWindow = results.timeWindows.index(winMS)
            if input_type.lower() == "logits":
                results.load_data(
                    load_pickle=True, keys_to_load=["logits_hw", "times", "featureTrue"]
                )

            time = df.iloc[0]["timeNN"].flatten().astype(np.float64)
            if during == "ripples":
                events = results.DataHelper.get_ripples_epochs(before=0.05, after=0.05)
            elif during == "freezing":
                events = results.DataHelper.get_freeze_epochs()
            elif during == "stims":
                events = results.DataHelper.get_stim_epochs()
            else:
                raise ValueError(
                    "Invalid 'during' parameter. Use 'ripples', 'freezing', or 'stims'."
                )

            full_true_pos2d = TsdFrame(
                t=time,
                d=getattr(results, results_attr)[f"_{phase}"]["featureTrue"][idWindow][
                    :, :2
                ].astype(np.float32),
                columns=["x", "y"],
            )

            if compute_type == "modulation_index":
                true_pos2d = full_true_pos2d
            elif compute_type == "overprediction":
                true_pos2d = full_true_pos2d.restrict(events)
            else:
                raise ValueError(
                    "Invalid compute_type. Use 'modulation_index' or 'overprediction'."
                )

            if input_type.lower() == "2d":
                pred_pos2d = TsdFrame(
                    t=time,
                    d=getattr(results, results_attr)[f"_{phase}"]["featurePred"][
                        idWindow
                    ][:, :2].astype(np.float32),
                    columns=["x", "y"],
                ).restrict(events)
            elif input_type.lower() == "logits":
                logits_pred = getattr(results, results_attr)[f"_{phase}"]["logits_hw"][
                    idWindow
                ].astype(np.float32)
                if len(logits_pred.shape) == 3:
                    bins = logits_pred.shape[1]
                elif len(logits_pred.shape) == 2:
                    bins = int(logits_pred.shape[1] ** 0.5)
                    logits_pred = logits_pred.reshape(logits_pred.shape[0], bins, bins)
                else:
                    raise ValueError(
                        "Logits array must be 2D or 3D. Found shape: {}".format(
                            logits_pred.shape
                        )
                    )
                pred_pos2d = TsdTensor(
                    t=time,
                    d=logits_pred,
                ).restrict(events)
            else:
                raise ValueError("Invalid input_type. Use '2d' or 'logits'.")

            H_true, _, _ = np.histogram2d(
                true_pos2d.values[:, 0],
                true_pos2d.values[:, 1],
                bins=bins,
                range=[[0, 1], [0, 1]],
                density=True,
            )
            if input_type.lower() == "2d":
                H_pred, _, _ = np.histogram2d(
                    pred_pos2d.values[:, 0],
                    pred_pos2d.values[:, 1],
                    bins=bins,
                    range=[[0, 1], [0, 1]],
                    density=True,
                )
            elif input_type.lower() == "logits":
                # we already have a 2D matrix of logits, so we can just use it directly its mean across the time dimension
                # to compare for the whole sess, just apply softmax across grid dims
                probs = softmax(
                    pred_pos2d.values, axis=(1, 2)
                )  # Apply softmax across the spatial bins
                H_pred = np.nanmean(
                    probs, axis=0
                ).T  # Transpose to match the orientation of H_true
                total_sum = np.nansum(H_pred)
                if total_sum > 0:
                    H_pred = (
                        H_pred / total_sum
                    )  # Normalize to make it a probability distribution
            else:
                raise ValueError("Invalid input_type. Use '2d' or 'logits'.")

            allowed = results.get_allowed_mask_for_bin_size(
                H_true.shape[0], H_true.shape[1]
            ).T
            smooth_true = topological_smooth(H_true, allowed, iterations=7)
            smooth_pred = topological_smooth(H_pred, allowed, iterations=7)
            baseline = smooth_true.copy()

            baseline = baseline / np.nansum(baseline)
            pred = smooth_pred / np.nansum(smooth_pred)
            eps = 1e-12
            valid_data_mask = (baseline + pred) > 1e-3

            if compute_type == "modulation_index":
                final = (pred - baseline) / (pred + baseline + eps)
            elif compute_type == "overprediction":
                final = pred - baseline
            else:
                raise ValueError(
                    "Invalid type specified. Use 'modulation_index' or 'overprediction'."
                )
            final[~valid_data_mask] = np.nan  # Mask out low-data regions

            # =================================================================
            # DEBUG PLOTTING BLOCK
            # =================================================================
            if debug:
                # 1. Compute the full un-restricted baseline just for the first debug plot
                full_H_true, _, _ = np.histogram2d(
                    full_true_pos2d.values[:, 0],
                    full_true_pos2d.values[:, 1],
                    bins=bins,
                    range=[[0, 1], [0, 1]],
                    density=True,
                )
                full_smooth_true = topological_smooth(
                    full_H_true, allowed, iterations=7
                )

                # 2. Setup colors and figure
                max_val = np.nanmax(np.abs(final))
                if max_val == 0 or np.isnan(max_val):
                    max_val = 1
                div_norm = mcolors.TwoSlopeNorm(
                    vmin=-max_val, vcenter=0.0, vmax=max_val
                )

                fig, axs = plt.subplots(1, 4, figsize=(16, 4))
                axs = axs.ravel()

                im0 = axs[0].imshow(
                    full_smooth_true.T,
                    extent=(0, 1, 0, 1),
                    cmap="cmc.batlow",
                    origin="lower",
                )
                axs[0].set_title(
                    f"{mouse_manipe} - {which}\nTrue Pos (Full Cond) n={full_true_pos2d.shape[0]})"
                )
                fig.colorbar(im0, ax=axs[0], shrink=0.6)

                events_H_true, _, _ = np.histogram2d(
                    full_true_pos2d.restrict(events).values[:, 0],
                    full_true_pos2d.restrict(events).values[:, 1],
                    bins=bins,
                    range=[[0, 1], [0, 1]],
                    density=True,
                )
                events_smooth_true = topological_smooth(
                    events_H_true, allowed, iterations=7
                )

                im1 = axs[1].imshow(
                    events_smooth_true.T,
                    extent=(0, 1, 0, 1),
                    cmap="cmc.batlow",
                    origin="lower",
                )
                axs[1].set_title(
                    f"True Pos ({during}, n={full_true_pos2d.restrict(events).values.shape[0]})"
                )
                fig.colorbar(im1, ax=axs[1], shrink=0.6)

                im2 = axs[2].imshow(
                    smooth_pred.T,
                    extent=(0, 1, 0, 1),
                    cmap="cmc.batlow",
                    origin="lower",
                )
                axs[2].set_title(f"Pred Pos ({during}, n={pred_pos2d.shape[0]})")
                fig.colorbar(im2, ax=axs[2], shrink=0.6)

                im3 = axs[3].imshow(
                    final.T,
                    extent=(0, 1, 0, 1),
                    norm=div_norm,
                    cmap="bwr",
                    origin="lower",
                )
                axs[3].set_title(
                    f"Difference Map ({compute_type})\nRed=Overpred, Blue=Under"
                )
                fig.colorbar(im3, ax=axs[3], shrink=0.6)

                # 3. Draw ZONEDEF rectangles on ALL axes to verify alignment!
                for ax in axs:
                    ax.axis("off")
                    for i, zone in enumerate(results.ZONEDEF):
                        zone = np.array(zone)
                        poly = Rectangle(
                            (zone[0, 0], zone[1, 0]),
                            width=zone[0, 1] - zone[0, 0],
                            height=zone[1, 1] - zone[1, 0],
                            alpha=0.8,
                            fill=False,
                            edgecolor=ZONE_COLORS[ZONELABELS[i]],
                            linewidth=2,
                            label=ZONELABELS[i],
                            zorder=10,
                        )
                        ax.add_patch(poly)

                plt.tight_layout()
                plt.show()
            # =================================================================

            group_label = manipe

            for i, label in enumerate(ZONELABELS):
                x_lim, y_lim = results.ZONEDEF[i]

                # Map continuous spatial coordinates [0, 1] to matrix bin indices
                x_start, x_end = int(x_lim[0] * bins), int(x_lim[1] * bins)
                y_start, y_end = int(y_lim[0] * bins), int(y_lim[1] * bins)

                # Calculate mean overprediction/reactivation metric for this zone
                mean_overpred = np.nanmean(final[x_start:x_end, y_start:y_end])

                rows.append(
                    {
                        "Mouse": mouse_manipe,
                        "Group": group_label,
                        "Zone": label,
                        "Overprediction": mean_overpred,
                        "Decoder": which.capitalize(),
                    }
                )

        # Create the master long-form DataFrame
        df_zones = pd.DataFrame(rows)

        return df_zones

    def barplot_zones_prediction(
        self,
        winMS: int,
        during="ripples",
        compute_type="modulation_index",
        input_type="logits",
        text_format="star",
        phase="cond",
        which="ann",
        path: Optional[str] = None,
        interactive: bool = False,
        debug: bool = False,
    ):
        """
        Plots the spatial overprediction bias per zone per experimental group.

        Parameters:
        ---------------------------------------------
        - winMS: The time window in milliseconds to analyze. Should be one of the available window sizes in the results_d
        - during: The behavioral epoch to analyze. Options are 'ripples', 'freezing', or 'stims'.
        - compute_type: The type of computation to perform. Options are 'modulation_index' or 'overprediction'.
            If 'modulation_index', the plot will show the normalized difference between predicted (during events) and true occupancy (during full sess).
            If 'overprediction', the plot will show the raw difference between predicted and true occupancy specifically during the specified events.
        - input_type: The type of input data to use. Options are '2d' or 'logits'.
            If '2d', the function uses the 2D predicted positions.
            If 'logits', the function uses the raw logits from the model.
        - text_format: The format of the statistical annotation text. Default is 'star'.
        - path: Optional path to save the generated plot. If None, the plot will not be saved.
        - interactive: If True, generates an interactive Plotly plot. If False, generates a static Matplotlib/Seaborn plot.
        - debug: If True, generates additional debug plots to visualize the true and predicted occupancy maps and their differences.


        Returns:
        ---------------------------------------------
        - Displays the generated plot (either interactive or static) and optionally saves it to the specified path.
        """
        df_zones = self._compute_spatial_overprediction(
            winMS=winMS,
            compute_type=compute_type,
            during=during,
            phase=phase,
            input_type=input_type,
            debug=debug,
            which=which,
        )

        group_order = sorted(df_zones["Group"].unique())
        zones = df_zones["Zone"].unique()

        # ----------------------------------------------------------------------
        # PATH A: INTERACTIVE PLOTLY PIPELINE
        # ----------------------------------------------------------------------
        if interactive:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            # Create a 1-row, N-column layout dynamically matching your zones count
            fig = make_subplots(
                rows=1,
                cols=len(zones),
                subplot_titles=[f"<b>{z} Zone</b>" for z in zones],
                shared_yaxes=True,
                horizontal_spacing=0.03,
            )

            # Detect mouse identifier column safely
            mouse_col = "Mouse" if "Mouse" in df_zones.columns else df_zones.columns[0]

            for i, zone in enumerate(zones):
                col_idx = i + 1
                zone_data = df_zones[df_zones["Zone"] == zone]

                # Plot traces for each experimental group
                for group in group_order:
                    g_data = zone_data[zone_data["Group"] == group]
                    if g_data.empty:
                        continue

                    raw_color = GROUPS_PALETTE.get(group, "xkcd:gray")
                    g_color = mcolors.to_hex(raw_color)

                    # 1. Overlay Box plot underlying architecture
                    fig.add_trace(
                        go.Box(
                            y=g_data["Overprediction"],
                            name=group,
                            marker_color=g_color,
                            boxpoints=False,  # We use explicit jitter/stripplot points below
                            line=dict(width=2.5),
                            fillcolor=g_color,
                            opacity=0.5,
                            showlegend=(i == 0),  # Avoid legendary duplicate pollution
                        ),
                        row=1,
                        col=col_idx,
                    )

                    # 2. Add Jittered Scatter markers for Interactive Mouse auditing
                    hover_text = [
                        f"Mouse: {row[mouse_col]}<br>Group: {group}<br>Value: {row['Overprediction']:.3f}"
                        for _, row in g_data.iterrows()
                    ]

                    fig.add_trace(
                        go.Scatter(
                            x=[group]
                            * len(g_data),  # Aligns horizontally with the Box trace
                            y=g_data["Overprediction"],
                            mode="markers",
                            name=group,
                            text=hover_text,
                            hoverinfo="text",
                            marker=dict(
                                color=g_color,
                                size=8,
                                opacity=0.85,
                                line=dict(width=1, color="black"),
                            ),
                            showlegend=False,
                        ),
                        row=1,
                        col=col_idx,
                    )

                # Add baseline horizontal threshold trace marker at y=0
                fig.add_shape(
                    type="line",
                    x0=-0.5,
                    x1=len(group_order) - 0.5,
                    y0=0,
                    y1=0,
                    line=dict(color="gray", width=1.5, dash="dash"),
                    row=1,
                    col=col_idx,
                )

            # Global Layout Customization
            title_text = f"Spatial {'Overprediction' if compute_type == 'overprediction' else 'Modulation'} Bias during Ripples ({winMS} ms)"

            if compute_type == "modulation_index":
                yaxis_title = (
                    r"$\Delta of Modulation Bias "
                    r"(\Delta = \frac{\mathrm{Pred}_{\mathrm{SWR}} - "
                    r"\mathrm{True}_{\mathrm{cond}}}"
                    r"{\mathrm{Pred}_{\mathrm{SWR}} + "
                    r"\mathrm{True}_{\mathrm{cond}}})$"
                )

            elif compute_type == "overprediction":
                yaxis_title = (
                    r"$\Delta of Overprediction "
                    r"(\Delta = \mathrm{Pred}_{\mathrm{SWR}} - "
                    r"\mathrm{True}_{\mathrm{SWR}}$)"
                )

            fig.update_layout(
                title_text=title_text,
                title_x=0.5,
                title_font=dict(size=16),
                template="plotly_white",
                height=600,
                width=300 * len(zones),
                yaxis_title=yaxis_title,
                showlegend=True,
                legend_title_text="Group",
            )
            # Clean up interactive tick angles across subplots
            for col_idx in range(1, len(zones) + 1):
                fig.update_xaxes(tickangle=45, row=1, col=col_idx)

            fig.show()

        else:
            from statannotations.Annotator import Annotator

            # Create a row or column of subplots (1 row, 5 columns)
            fig, axs = plt.subplots(1, len(zones), figsize=(20, 8), sharey=True)
            if len(zones) == 1:
                axs = [axs]

            for i, zone in enumerate(zones):
                ax = axs[i]
                zone_data = df_zones[df_zones["Zone"] == zone]

                # 1. Boxplot per zone
                sns.boxplot(
                    data=zone_data,
                    x="Group",
                    y="Overprediction",
                    order=group_order,
                    palette=GROUPS_PALETTE,
                    width=0.6,
                    fliersize=0,
                    boxprops=dict(alpha=0.6),
                    ax=ax,
                    linewidth=3,
                )

                # 2. Stripplot per zone
                sns.stripplot(
                    data=zone_data,
                    x="Group",
                    y="Overprediction",
                    order=group_order,
                    palette=GROUPS_PALETTE,
                    size=8,
                    jitter=0.2,
                    linewidth=1.5,
                    edgecolor="black",
                    ax=ax,
                    alpha=0.7,
                )

                # --- STATS PER ZONE ---
                other_groups = [g for g in group_order if g != "PAG"]
                box_pairs = [("PAG", other) for other in other_groups] + [
                    ("MFB", "Known")
                ]

                if len(zone_data) > 0:
                    try:
                        annotator = Annotator(
                            ax,
                            box_pairs,
                            data=zone_data,
                            x="Group",
                            y="Overprediction",
                            order=group_order,
                        )
                        annotator.configure(
                            test="t-test_ind",
                            text_format=text_format,
                            loc="inside",
                            comparisons_correction="Bonferroni",
                            hide_non_significant=True,
                        )
                        annotator.apply_and_annotate()
                    except Exception:
                        pass  # Handle edge cases gracefully if specific pairs are missing

                # Styling tweaks
                ax.set_title(f"{zone} Zone", fontsize=12, fontweight="bold")
                ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
                ax.set_xlabel("")
                ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

                if i == 0:
                    if compute_type == "modulation_index":
                        ax.set_ylabel(
                            r"$\Delta$ of Modulation Bias "
                            r"$(\Delta = \frac{\mathrm{Pred}_{\mathrm{SWR}} - "
                            r"\mathrm{True}_{\mathrm{cond}}}"
                            r"{\mathrm{Pred}_{\mathrm{SWR}} + "
                            r"\mathrm{True}_{\mathrm{cond}}})$"
                        )
                    elif compute_type == "overprediction":
                        ax.set_ylabel(
                            r"$\Delta$ of Overprediction "
                            r"$(\Delta = \mathrm{Pred}_{\mathrm{SWR}} - "
                            r"\mathrm{True}_{\mathrm{SWR}})$"
                        )
                else:
                    ax.set_ylabel("")

            plt.suptitle(
                f"Spatial "
                f"{'Overprediction' if compute_type == 'overprediction' else 'Modulation'} "
                f"Bias during Ripples ({winMS} ms) ({which.capitalize()} Decoder)",
                fontsize=16,
                y=1.05,
            )

            sns.despine()
            plt.tight_layout()

            if path is not None:
                os.makedirs(path, exist_ok=True)
                plt.savefig(
                    os.path.join(
                        path,
                        f"bias_during_{during}_by_manipe_{text_format}_{compute_type}_{winMS}ms_{which}.png",
                    ),
                    bbox_inches="tight",
                )
            plt.show()

    def _compute_spatial_proportion(
        self, winMS: int, during: str, input_type: str = "2d", phase="cond"
    ):
        """Computes the proportion of discrete events (e.g., individual ripples)
        whose dominant neural predictions fall within each defined spatial zone.
        """
        rows = []

        if input_type.lower() == "2d":
            results_attr = "resultsNN_phase"
        elif input_type.lower() == "logits":
            results_attr = "resultsNN_phase_pkl"
        else:
            raise ValueError("Invalid input_type. Use '2d' or 'logits'.")

        # Loop through your existing dataframe structure grouped by mouse and manipulation
        for (mouse_manipe, manipe), df in self.results_df.xs(
            (winMS, phase), level=("winMS", "phase")
        ).groupby(by=["mouse_name", "manipe"]):
            results = df.iloc[0].results
            idWindow = results.timeWindows.index(winMS)

            # Ensure logits are loaded into memory if needed
            if input_type.lower() == "logits":
                results.load_data(load_pickle=True, keys_to_load=["logits_hw", "times"])

            time = df.iloc[0]["timeNN"].flatten().astype(np.float64)

            # Isolate the targeted event epochs
            if during == "ripples":
                events = results.DataHelper.get_ripples_epochs(before=0.07, after=0.07)
            elif during == "freezing":
                events = results.DataHelper.get_freeze_epochs()
            elif during == "stims":
                events = results.DataHelper.get_stim_epochs()
            else:
                raise ValueError(
                    "Invalid 'during' parameter. Use 'ripples', 'freezing', or 'stims'."
                )

            # --- Extract Predictions based on Input Type ---
            if input_type.lower() == "2d":
                pred_data = TsdFrame(
                    t=time,
                    d=getattr(results, results_attr)[f"_{phase}"]["featurePred"][
                        idWindow
                    ][:, :2],
                    columns=["x", "y"],
                )
            elif input_type.lower() == "logits":
                logits_pred = getattr(results, results_attr)[f"_{phase}"]["logits_hw"][
                    idWindow
                ].astype(np.float32)

                # Handle flattened vs 3D shapes
                if len(logits_pred.shape) == 3:
                    bins = logits_pred.shape[1]
                elif len(logits_pred.shape) == 2:
                    bins = int(logits_pred.shape[1] ** 0.5)
                    logits_pred = logits_pred.reshape(logits_pred.shape[0], bins, bins)
                else:
                    raise ValueError(
                        f"Logits array must be 2D or 3D. Found shape: {logits_pred.shape}"
                    )

                # Apply softmax to convert logits to probabilities, then build TsdTensor
                probs = softmax(logits_pred, axis=(1, 2))
                pred_data = TsdTensor(t=time, d=probs)

            # Restrict events to only those where we have prediction support
            events = events.intersect(pred_data.time_support)
            total_events = len(events)

            # Initialize counts for each zone to 0 for this session
            zone_counts = {label: 0 for label in ZONELABELS}

            if total_events > 0:
                # Loop through each discrete interval (e.g., one specific ripple)
                for event in events:
                    event_pred = pred_data.restrict(event)
                    if len(event_pred) == 0:
                        continue

                    # ========================================================
                    # ZONE CLASSIFICATION LOGIC
                    # ========================================================
                    if input_type.lower() == "2d":
                        # Legacy Center-of-Mass for 2D points
                        mean_x = np.nanmean(event_pred.values[:, 0])
                        mean_y = np.nanmean(event_pred.values[:, 1])

                        for i, label in enumerate(ZONELABELS):
                            x_lim, y_lim = results.ZONEDEF[i]
                            if (x_lim[0] <= mean_x <= x_lim[1]) and (
                                y_lim[0] <= mean_y <= y_lim[1]
                            ):
                                zone_counts[label] += 1
                                break

                    elif input_type.lower() == "logits":
                        # Dominant Probability Mass for sweeping replays
                        # Average the probabilities across the event duration, and transpose to [X, Y]
                        event_prob_map = np.nanmean(event_pred.values, axis=0).T

                        best_zone = None
                        max_mass = -1.0

                        for i, label in enumerate(ZONELABELS):
                            x_lim, y_lim = results.ZONEDEF[i]

                            x_start, x_end = int(x_lim[0] * bins), int(x_lim[1] * bins)
                            y_start, y_end = int(y_lim[0] * bins), int(y_lim[1] * bins)

                            # Sum the total probability mass that fell into this specific zone
                            zone_mass = np.nansum(
                                event_prob_map[x_start:x_end, y_start:y_end]
                            )

                            # Determine the "winning" zone for this replay
                            if zone_mass > max_mass:
                                max_mass = zone_mass
                                best_zone = label

                        if best_zone is not None:
                            zone_counts[best_zone] += 1

            # Package statistics for long-form DataFrame conversion
            group_label = manipe
            for label in ZONELABELS:
                proportion = (
                    (zone_counts[label] / total_events) if total_events > 0 else 0.0
                )

                rows.append(
                    {
                        "Mouse": mouse_manipe,
                        "Group": group_label,
                        "Zone": label,
                        "Proportion": proportion,
                        "Total_Events": total_events,
                    }
                )

        # Build and return the master long-form DataFrame
        df_zones = pd.DataFrame(rows)
        return df_zones

    def barplot_zones_proportion_count(
        self,
        winMS: int,
        during: str = "ripples",
        phase: str = "cond",
        input_type: str = "logits",  # Changed default to logits to leverage replay capability
        text_format: str = "star",
        path: Optional[str] = None,
    ):
        """Generates a multi-panel boxplot comparing the discrete event prediction proportions
        across zones and animal groups.
        """

        # Fetch data processed by the updated event-counting logic
        df_zones = self._compute_spatial_proportion(
            winMS=winMS, during=during, input_type=input_type, phase=phase
        )

        # Sort the manipulation groups consistently
        group_order = sorted(df_zones["Group"].unique())
        zones = df_zones["Zone"].unique()

        # Dynamically fit the subplot column amount based on unique zones
        fig, axs = plt.subplots(1, len(zones), figsize=(20, 8), sharey=True)

        # Catch instances where only 1 zone exists to avoid indexing errors
        if len(zones) == 1:
            axs = [axs]

        for i, zone in enumerate(zones):
            ax = axs[i]
            zone_data = df_zones[df_zones["Zone"] == zone]

            # 1. Boxplot distribution per group within this zone
            sns.boxplot(
                data=zone_data,
                x="Group",
                y="Proportion",
                order=group_order,
                palette=GROUPS_PALETTE,
                width=0.6,
                fliersize=0,
                boxprops=dict(alpha=0.6),
                ax=ax,
                linewidth=3,
            )

            # 2. Stripplot overlay to visualize individual mouse points
            sns.stripplot(
                data=zone_data,
                x="Group",
                y="Proportion",
                order=group_order,
                palette=GROUPS_PALETTE,
                size=8,
                jitter=0.2,
                linewidth=1.5,
                edgecolor="black",
                ax=ax,
                alpha=0.7,
            )

            # --- Statistical Testing Setup ---
            other_groups = [g for g in group_order if g != "PAG"]
            box_pairs = [("PAG", other) for other in other_groups]

            if "MFB" in group_order and "Known" in group_order:
                box_pairs.append(("MFB", "Known"))

            if len(zone_data) > 0 and len(group_order) > 1:
                try:
                    annotator = Annotator(
                        ax,
                        box_pairs,
                        data=zone_data,
                        x="Group",
                        y="Proportion",
                        order=group_order,
                    )
                    annotator.configure(
                        test="t-test_ind",
                        text_format=text_format,
                        loc="inside",
                        comparisons_correction="Bonferroni",
                        hide_non_significant=True,
                    )
                    annotator.apply_and_annotate()
                except Exception:
                    pass

            # Individual subplot formatting tweaks
            ax.set_title(f"{zone} Zone", fontsize=14, fontweight="bold")
            ax.set_xlabel("")
            ax.set_xticklabels(
                ax.get_xticklabels(), rotation=45, ha="right", fontsize=11
            )

            if i == 0:
                ax.set_ylabel("Proportion of Discrete Events", fontsize=12)
            else:
                ax.set_ylabel("")

        plt.suptitle(
            f"Proportion of Replays Dominated by Spatial Zones during {during.capitalize()}",
            fontsize=16,
            y=1.02,
            fontweight="bold",
        )
        sns.despine()
        plt.tight_layout()

        if path is not None:
            os.makedirs(path, exist_ok=True)
            filename = (
                f"event_proportion_during_{during}_by_manipe_{text_format}_{winMS}ms"
            )
            plt.savefig(
                os.path.join(path, filename + ".png"), dpi=300, bbox_inches="tight"
            )
            plt.savefig(os.path.join(path, filename + ".svg"))

        plt.show()

    def compute_kudrimoti_variance(
        self,
        winMS=100,
        task_phase: str = "cond",
        subtask: Optional[str] = None,
        subsleep: Optional[str] = None,
        pre_phase: str = "pre_sleep",
        post_phase: str = "post_sleep",
        subpre: Optional[str] = None,
        subpost: Optional[str] = None,
    ):
        """Computes Explained Variance (EV) and Reverse Explained Variance (REV)
        based on the Kudrimoti et al. 1999 pairwise correlation design.
        """
        rows = []
        bin_size_sec = winMS / 1000.0

        # Fallback mechanism to ensure default behavior remains unchanged
        eff_subpre = subpre if subpre is not None else subsleep
        eff_subpost = subpost if subpost is not None else subsleep
        if pre_phase != "pre_sleep" or post_phase != "post_sleep":
            print(
                f"Warning: 'pre_phase' is set to '{pre_phase}' and 'post_phase' is set to '{post_phase}'. Ensure these match your DataHelper epoch definitions."
            )

        if subpre is not None:
            print(
                f"Warning: 'subpre' is explicitly set to '{subpre}'. This will override 'subsleep' ({subsleep}) for the {pre_phase} phase."
            )
        if subpost is not None:
            print(
                f"Warning: 'subpost' is explicitly set to '{subpost}'. This will override 'subsleep' ({subsleep}) for the {post_phase} phase."
            )

        # Grouping sessions via your dataframe loop architecture
        for (mouse_name, manipe), df in self.results_df.groupby(
            by=["mouse_name", "manipe"]
        ):
            results = df.iloc[0].results

            # 1. Fetch Spike trains (TsGroup)
            spike_group = results.DataHelper.get_spike_data()
            if len(spike_group) < 4:  # Minimum cells required for reliable matrix math
                continue

            try:
                pre_test, _ = results.get_epoch_interval("pre_test")
                pre_epoch, _ = results.get_epoch_interval(pre_phase)
                task_epoch, _ = results.get_epoch_interval(task_phase)
                post_test, _ = results.get_epoch_interval("post_test")
                post_epoch, _ = results.get_epoch_interval(post_phase)
            except Exception as e:
                # Fallback wrapper if explicitly designated within your helper setup
                print(
                    f"Could not retrieve epochs for {mouse_name} ({manipe}): {e}. Skipping session."
                )
                continue

            def get_sub_intervals(sub_name):
                """Helper to retrieve sub-intervals cleanly.
                Supports intersecting multiple sub-states separated by '+' (e.g., 'mov+ripples').
                """
                sub_name = sub_name.lower()

                # Split by '+' to handle combinations like "mov+ripples"
                components = [comp.strip() for comp in sub_name.split("+")]

                combined_intervals = None

                for comp in components:
                    if "ripple" in comp:
                        current_intervals = results.DataHelper.get_ripples_epochs(
                            before=0.07, after=0.07
                        )
                    elif "freeze" in comp:
                        current_intervals = results.DataHelper.get_freeze_epochs()
                    elif "mov" in comp:
                        current_intervals = results.DataHelper.get_mov_epochs()
                    elif "sws" in comp or "nrem" in comp:
                        current_intervals = results.DataHelper.get_sws_epochs(
                            network_path=results.network_path
                        )
                    elif "rem" in comp:
                        current_intervals = results.DataHelper.get_rem_epochs(
                            network_path=results.network_path
                        )
                    else:
                        raise ValueError(f"Unknown subtask/subsleep component: {comp}")

                    # Intersect sequentially if multiple components exist
                    if combined_intervals is None:
                        combined_intervals = current_intervals
                    else:
                        combined_intervals = combined_intervals.intersect(
                            current_intervals
                        )

                return combined_intervals

            if subtask is not None:
                try:
                    task_epoch = task_epoch.intersect(get_sub_intervals(subtask))
                except AttributeError as e:
                    print(
                        f"Warning: DataHelper missing sub-epoch generator for '{subtask}': {e}. Using raw phase."
                    )

            if eff_subpre is not None:
                try:
                    pre_epoch = pre_epoch.intersect(get_sub_intervals(eff_subpre))
                except AttributeError as e:
                    print(
                        f"Warning: DataHelper missing sub-epoch generator for '{eff_subpre}': {e}. Using raw phase."
                    )

            if eff_subpost is not None:
                try:
                    post_epoch = post_epoch.intersect(get_sub_intervals(eff_subpost))
                except AttributeError as e:
                    print(
                        f"Warning: DataHelper missing sub-epoch generator for '{eff_subpost}': {e}. Using raw phase."
                    )

            # 3. Bin spike data across the entire session to ensure shared structural alignments
            # Quantize neural spike times into uniform temporal bin counts (Q-Matrix)
            q_matrix = spike_group.count(bin_size_sec)

            # 4. Restrict Q-matrices to their respective behavioral phases
            q_pre_test = q_matrix.restrict(pre_test).values
            q_pre = q_matrix.restrict(pre_epoch).values
            q_task = q_matrix.restrict(task_epoch).values
            q_post_test = q_matrix.restrict(post_test).values
            q_post = q_matrix.restrict(post_epoch).values

            # Filter out completely silent cells within these segments to avoid NaN covariances
            active_cells = (
                (np.std(q_pre_test, axis=0) > 0)
                & (np.std(q_pre, axis=0) > 0)
                & (np.std(q_task, axis=0) > 0)
                & (np.std(q_post_test, axis=0) > 0)
                & (np.std(q_post, axis=0) > 0)
            )

            if np.sum(active_cells) < 4:
                continue

            q_pre_test = q_pre_test[:, active_cells]
            q_pre = q_pre[:, active_cells]
            q_task = q_task[:, active_cells]
            q_post_test = q_post_test[:, active_cells]
            q_post = q_post[:, active_cells]

            # 5. Compute Cell-by-Cell Pearson Correlation Matrices
            corr_pre = np.corrcoef(q_pre, rowvar=False)
            corr_task = np.corrcoef(q_task, rowvar=False)
            corr_post = np.corrcoef(q_post, rowvar=False)

            # 6. Extract Upper Triangular Indices (excluding the identity self-correlation diagonal)
            iu = np.triu_indices(corr_pre.shape[0], k=1)
            v_pre = corr_pre[iu]
            v_task = corr_task[iu]
            v_post = corr_post[iu]

            # Replace any residual interior NaNs with 0
            v_pre = np.nan_to_num(v_pre)
            v_task = np.nan_to_num(v_task)
            v_post = np.nan_to_num(v_post)

            # 7. Compute Inter-epoch Similarity Coefficients (R-values)
            r_task_pre = np.corrcoef(v_task, v_pre)[0, 1]
            r_task_post = np.corrcoef(v_task, v_post)[0, 1]
            r_post_pre = np.corrcoef(v_post, v_pre)[0, 1]

            # Handle potential correlation boundary edge issues
            eps = 1e-6
            denom_ev = np.sqrt((1 - r_task_pre**2) * (1 - r_post_pre**2))
            denom_rev = np.sqrt((1 - r_task_post**2) * (1 - r_post_pre**2))

            # 8. Compute final Partial Variances
            if denom_ev > eps and denom_rev > eps:
                ev_val = ((r_task_post - (r_task_pre * r_post_pre)) / denom_ev) ** 2
                rev_val = ((r_task_pre - (r_task_post * r_post_pre)) / denom_rev) ** 2
            else:
                ev_val, rev_val = np.nan, np.nan

            rows.append(
                {
                    "Mouse": mouse_name,
                    "Group": manipe,
                    "EV": ev_val * 100,
                    "REV": rev_val * 100,
                    "R_Task_PreTest": r_task_pre,
                    "R_Task_PostTest": r_task_post,
                    "R_Post_Pre": r_post_pre,
                    "MeanRate_PreTest": float(np.mean(q_pre_test))
                    if q_pre_test.size
                    else np.nan,
                    "MeanRate_Task": float(np.mean(q_task)) if q_task.size else np.nan,
                    "MeanRate_PostTest": float(np.mean(q_post_test))
                    if q_post_test.size
                    else np.nan,
                    # Maintain backwards compatible keys for plotting/saving scripts:
                    "MeanRate_PreSleep": float(np.mean(q_pre))
                    if q_pre.size
                    else np.nan,
                    "MeanRate_PostSleep": float(np.mean(q_post))
                    if q_post.size
                    else np.nan,
                    # Add explicit phase keys in case you want to pull them properly:
                    "MeanRate_PrePhase": float(np.mean(q_pre))
                    if q_pre.size
                    else np.nan,
                    "MeanRate_PostPhase": float(np.mean(q_post))
                    if q_post.size
                    else np.nan,
                    "N_ActiveCells": int(np.sum(active_cells)),
                }
            )

        return pd.DataFrame(rows)

    def plot_kudrimoti_results(
        self,
        winMS=100,
        task_phase="cond",
        subtask: Optional[str] = None,
        subsleep: Optional[str] = None,
        pre_phase: str = "pre_sleep",
        post_phase: str = "post_sleep",
        subpre: Optional[str] = None,
        subpost: Optional[str] = None,
        save_path: Optional[str] = None,
    ):
        # Run the core computation
        df_results = self.compute_kudrimoti_variance(
            winMS=winMS,
            task_phase=task_phase,
            subtask=subtask,
            subsleep=subsleep,
            pre_phase=pre_phase,
            post_phase=post_phase,
            subpre=subpre,
            subpost=subpost,
        )

        # Convert to long-form for seaborn grouping by Metric type (EV vs REV)
        df_melted = df_results.melt(
            id_vars=["Mouse", "Group"],
            value_vars=["EV", "REV"],
            var_name="Metric",
            value_name="Percentage",
        )

        unique_groups = df_melted["Group"].unique()
        fig, axs = plt.subplots(
            1, len(unique_groups), figsize=(5 * len(unique_groups), 6), sharey=True
        )

        if len(unique_groups) == 1:
            axs = [axs]

        for idx, group in enumerate(unique_groups):
            ax = axs[idx]
            group_data = df_melted[df_melted["Group"] == group]

            sns.boxplot(
                data=group_data,
                x="Metric",
                y="Percentage",
                palette="Set2",
                width=0.5,
                ax=ax,
                boxprops=dict(alpha=0.6),
            )
            sns.stripplot(
                data=group_data,
                x="Metric",
                y="Percentage",
                color="black",
                size=6,
                jitter=0.15,
                ax=ax,
            )

            # Paired Comparison test: EV vs REV within group
            box_pairs = [("EV", "REV")]
            annotator = Annotator(
                ax, box_pairs, data=group_data, x="Metric", y="Percentage"
            )
            annotator.configure(
                test="Wilcoxon", text_format="star", loc="inside"
            )  # Matching your MATLAB Wilcoxon choice
            annotator.apply_and_annotate()

            ax.set_title(f"Group: {group}")
            ax.set_xlabel("")
            if idx > 0:
                ax.set_ylabel("")
            else:
                ax.set_ylabel("% Variance Explained")

        # Resolve sub-states for title and saving
        eff_subpre = subpre if subpre is not None else subsleep
        eff_subpost = subpost if subpost is not None else subsleep

        plt.suptitle(
            f"Pairwise Coupling Reactivation\n"
            f"({pre_phase.upper()} {eff_subpre or ''} -> {task_phase.upper()} {subtask or ''} -> {post_phase.upper()} {eff_subpost or ''})\n"
            f"Window Size: {winMS} ms",
            fontsize=14,
            y=1.05,
        )
        sns.despine()
        plt.tight_layout()

        if save_path:
            os.makedirs(save_path, exist_ok=True)
            filename = (
                f"kudrimoti_reactivation_"
                f"pre_{pre_phase}_{eff_subpre or 'all'}_"
                f"task_{task_phase}_{subtask or 'all'}_"
                f"post_{post_phase}_{eff_subpost or 'all'}_{winMS}ms"
            )
            plt.savefig(
                os.path.join(save_path, filename + ".png"),
                bbox_inches="tight",
                dpi=300,
            )
            plt.savefig(
                os.path.join(save_path, filename + ".svg"),
            )
        plt.show()

    def compute_ev_behavior_correlation(
        self,
        winMS=100,
        df_ev: Optional[pd.DataFrame] = None,
        task_phase="cond",
        subtask: Optional[str] = None,
        subsleep: Optional[str] = None,
        pre_phase: str = "pre_sleep",
        post_phase: str = "post_sleep",
        subpre: Optional[str] = None,
        subpost: Optional[str] = None,
        zone: str = "Shock",
        num_sess: int = 4,
        compute_type: str = "relative",
    ):
        """Extracts Kudrimoti EV metrics and correlates them with differences
        in Shock Zone (SZ) occupancy and first entry latency between Pre and Post tests.
        """

        rows = []

        # 1. Reuse our previously defined Kudrimoti function to collect raw EV metrics per session
        if df_ev is None:
            df_ev = self.compute_kudrimoti_variance(
                winMS=winMS,
                task_phase=task_phase,
                subtask=subtask,
                subsleep=subsleep,
                pre_phase=pre_phase,
                post_phase=post_phase,
                subpre=subpre,
                subpost=subpost,
            )

        # 2. Gather behavioral parameters alongside neural metrics per session
        for idx, row in df_ev.iterrows():
            mouse_name = row["Mouse"]
            group_label = row["Group"]
            ev_val = row["EV"]

            if np.isnan(ev_val):
                continue

            # Isolate target dataset dataframe structures for specific session info
            df_session = self.results_df.xs(
                (mouse_name, group_label), level=("mouse_name", "manipe")
            )
            if df_session.empty:
                continue

            results = df_session.iloc[0].results

            try:
                occup_pre = results.DataHelper.get_zone_occupancy(
                    session_type="TestPre", zone=zone
                )
                occup_post = results.DataHelper.get_zone_occupancy(
                    session_type="TestPost", zone=zone, num_sess=num_sess
                )

                latency_pre = results.DataHelper.get_first_entry_latency(
                    session_type="TestPre",
                    zone=zone,
                    max_duration=600,
                )
                latency_post = results.DataHelper.get_first_entry_latency(
                    session_type="TestPost",
                    zone=zone,
                    max_duration=600,
                    num_sess=num_sess,
                )

                pos_xy = results.DataHelper.old_positions[:, :2]
                pos_pre_test = pos_xy[results.full_preMask, :2]
                pos_cond_test = pos_xy[results.condMask, :2]
                pos_post_test = pos_xy[results.postMask, :2]

                thigmo_pre = results.DataHelper.compute_distance_weighted_thigmo(
                    pos_pre_test
                )
                thigmo_cond = results.DataHelper.compute_distance_weighted_thigmo(
                    pos_cond_test
                )
                thigmo_post = results.DataHelper.compute_distance_weighted_thigmo(
                    pos_post_test
                )

                diff_latency = latency_post - latency_pre

                if compute_type == "relative":
                    diff_occup = ((occup_post - occup_pre) / occup_pre) * 100.0
                    diff_thigmo_post = (
                        (thigmo_post - thigmo_cond) / thigmo_cond
                    ) * 100.0
                    diff_thigmo_cond = ((thigmo_cond - thigmo_pre) / thigmo_pre) * 100.0
                elif compute_type == "absolute":
                    diff_occup = occup_post - occup_pre
                    diff_thigmo_post = thigmo_post - thigmo_cond
                    diff_thigmo_cond = thigmo_cond - thigmo_pre
                else:
                    raise ValueError(
                        "Invalid type specified. Use 'relative' or 'absolute'."
                    )

                rows.append(
                    {
                        "Mouse": mouse_name,
                        "Group": group_label,
                        "EV": ev_val,
                        "Delta_Occupancy": diff_occup,
                        "Delta_Latency": diff_latency,
                        "Delta_Thigmotaxis_Cond": diff_thigmo_cond,
                        "Delta_Thigmotaxis_Post": diff_thigmo_post,
                        "Number_of_Sessions": num_sess,
                    }
                )
            except ValueError as e:
                # Fallback if your helper uses direct properties or raw tracking frames
                print(
                    f"Could not compute behavioral deltas for {mouse_name} ({group_label}): {e}. Skipping session."
                )
                continue

        return pd.DataFrame(rows)

    def inspect_mouse_trajectories(
        self, zone: str = "Shock", max_duration=2000, save_path: Optional[str] = None
    ):
        """Generates trajectory plots for each mouse across TestPre and TestPost sessions.
        Includes a localized sequential colormap showing ±10 frames around the first entry
        to distinguish real behavioral entries from tracking artifacts.
        """
        import matplotlib.patches as patches

        try:
            zone_idx = ZONELABELS.index(zone)
            x_lim, y_lim = ZONEDEF[zone_idx]
        except NameError:
            print(
                "Error: ZONELABELS or ZONEDEF parameters are not accessible within scope."
            )
            return

        for (mouse_name, group_label), df_session in self.results_df.groupby(
            level=["mouse_name", "manipe"]
        ):
            if df_session.empty:
                continue

            results: Mouse_Results = df_session.iloc[0].results
            try:
                x_lim, y_lim = results.ZONEDEF[zone_idx]
            except Exception:
                print(
                    f"Warning: Could not retrieve zone limits for {zone} in mouse {mouse_name}. Using default ZONEDEF values."
                )
            data_helper = results.DataHelper

            # Setup subplots for side-by-side session inspection (Pre vs Post)
            fig, axs = plt.subplots(1, 3, figsize=(15, 6.5), sharex=True, sharey=True)
            sessions = ["TestPre", "Cond", "TestPost"]

            print(
                f"Generating diagnostic trajectory verification for mouse: {mouse_name}..."
            )

            # Keep track of session-specific metrics to compute overall Delta at the end
            session_metrics = {
                "TestPre": {"occ": np.nan, "lat": np.nan, "thigmo": np.nan},
                "Cond": {"occ": np.nan, "lat": np.nan, "thigmo": np.nan},
                "TestPost": {"occ": np.nan, "lat": np.nan, "thigmo": np.nan},
            }

            for col_idx, session_type in enumerate(sessions):
                ax = axs[col_idx]

                # --- Exact replication of underlying slicing logic ---
                session_names = data_helper.fullBehavior["Times"].get(
                    "sessionNames", []
                )
                starts = data_helper.fullBehavior["Times"].get("sessionStart", [])
                stops = data_helper.fullBehavior["Times"].get("sessionStop", [])

                session_id = [
                    idx
                    for idx, name in enumerate(session_names)
                    if session_type.lower() in name.lower()
                ]
                if not session_id:
                    ax.text(
                        0.5,
                        0.5,
                        "Session Not Found",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                    )
                    continue

                full_latency = []
                full_occupancy = []
                full_thigmotaxis = []
                for i, sess_id in enumerate(session_id):
                    if i >= 2:
                        continue

                    session_interval = IntervalSet(
                        start=starts[sess_id], end=stops[sess_id]
                    )
                    pos_tsd = TsdFrame(
                        t=data_helper.fullBehavior["positionTime"].flatten(),
                        d=data_helper.fullBehavior["Positions"],
                    ).restrict(session_interval)

                    my_data = pos_tsd.values
                    my_data = my_data[~np.isnan(my_data).any(axis=1)]  # Remove NaNs
                    ax.scatter(
                        my_data[0, 0],
                        my_data[0, 1],
                        color="green",
                        marker="*",
                        s=50,
                    )

                    if len(pos_tsd) == 0:
                        ax.text(
                            0.5,
                            0.5,
                            "Empty Position Data",
                            ha="center",
                            va="center",
                            transform=ax.transAxes,
                        )
                        continue

                    x_coords = pos_tsd.values[:, 0]
                    y_coords = pos_tsd.values[:, 1]
                    t_coords = pos_tsd.times()

                    # Calculate mask vectors for global visualization
                    in_zone_mask = (
                        (x_coords >= x_lim[0])
                        & (x_coords <= x_lim[1])
                        & (y_coords >= y_lim[0])
                        & (y_coords <= y_lim[1])
                    )

                    # Fetch computed scalars using your helper functions
                    try:
                        computed_occup = (
                            data_helper.get_zone_occupancy(
                                session_type=session_type, zone=zone
                            )
                            * 100.0
                        )
                        computed_latency = data_helper.get_first_entry_latency(
                            session_type=session_type,
                            zone=zone,
                            max_duration=max_duration,
                        )
                        computed_thigmo = data_helper.compute_distance_weighted_thigmo(
                            pos_tsd.values[:, :2]
                        )
                        full_occupancy.append(computed_occup)
                        full_latency.append(computed_latency)
                        full_thigmotaxis.append(computed_thigmo)
                    except Exception:
                        computed_occup, computed_latency = np.nan, np.nan

                    # 1. Plot entire session path background (lightgray)
                    ax.plot(
                        x_coords,
                        y_coords,
                        color="lightgray",
                        alpha=0.5,
                        linewidth=1,
                        # label="Full Path",
                    )

                    # 2. Highlight all points detected inside the zone natively (crimson dots)
                    ax.scatter(
                        x_coords[in_zone_mask],
                        y_coords[in_zone_mask],
                        color="crimson",
                        s=3,
                        alpha=0.2,
                        #     label="In-Zone",
                    )

                    # 3. --- TIME-WINDOW CMAP AROUND FIRST ENTRY ---
                    # Replicate the drop_short_intervals(1.0) logic to find the exact true entry frame
                    in_zone_intervalset = (
                        Tsd(t=t_coords, d=in_zone_mask.astype(int))
                        .threshold(0.5, "above")
                        .time_support
                    )
                    in_zone_intervalset = in_zone_intervalset.drop_short_intervals(1.0)

                    if in_zone_intervalset.tot_length() > 1:
                        first_entry_time = in_zone_intervalset.as_units("s").start[0]
                        # Find closest index matching this specific timestamps
                        entry_idx = np.argmin(
                            np.abs(pos_tsd.times("s") - first_entry_time)
                        )

                        # Window slice bounds: safely bounded by array limits
                        start_w = max(0, entry_idx - 10)
                        end_w = min(len(pos_tsd), entry_idx + 11)

                        x_window = x_coords[start_w:end_w]
                        y_window = y_coords[start_w:end_w]
                        time_steps = np.arange(
                            start_w - entry_idx, end_w - entry_idx
                        )  # Relative to entry (0)

                        # Plot window path as a connected dark line to track chronological vector direction
                        ax.plot(
                            x_window,
                            y_window,
                            color="dimgray",
                            linewidth=1.5,
                            linestyle="-",
                            alpha=0.8,
                        )

                        # Scatter plot colored by relative step index (-10 to +10)
                        sc = ax.scatter(
                            x_window,
                            y_window,
                            c=time_steps,
                            cmap="viridis",
                            s=50,
                            edgecolor="black",
                            linewidth=0.6,
                            zorder=5,
                            # label="Entry Window",
                        )

                        if sess_id == session_id[-1]:
                            cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
                            cbar.set_label("Relative Frame (0=Entry)", fontsize=9)
                            cbar.ax.tick_params(labelsize=8)

                computed_occup = np.nanmin(full_occupancy) if full_occupancy else np.nan
                session_metrics[session_type]["occ"] = computed_occup
                computed_latency = np.nanmin(full_latency) if full_latency else np.nan
                session_metrics[session_type]["lat"] = computed_latency
                computed_thigmo = (
                    np.nanmin(full_thigmotaxis) if full_thigmotaxis else np.nan
                )
                session_metrics[session_type]["thigmo"] = computed_thigmo
                # 4. Draw explicit ZONEDEF bounding box patch
                zone_width = x_lim[1] - x_lim[0]
                zone_height = y_lim[1] - y_lim[0]
                rect = patches.Rectangle(
                    (x_lim[0], y_lim[0]),
                    zone_width,
                    zone_height,
                    linewidth=2,
                    edgecolor="blue",
                    facecolor="blue",
                    alpha=0.08,
                    linestyle="--",
                )
                ax.add_patch(rect)

                # Axis layout titles
                ax.set_title(
                    f"{session_type}\nOccupancy: {computed_occup:.2f}%\nLatency: {f'{computed_latency:.1f}s' if not np.isnan(computed_latency) else 'None'}\nThigmotaxis: {computed_thigmo:.3f}",
                    fontsize=11,
                    fontweight="bold",
                )
                ax.set_xlabel("X Tracking Coordinates")
                if col_idx == 0:
                    ax.set_ylabel("Y Tracking Coordinates")
                    ax.legend(loc="lower left", fontsize=9)
                ax.grid(True, linestyle=":", alpha=0.5)

            # Compute delta evaluations for output verification banner
            d_occ = (
                100
                * (
                    session_metrics["TestPost"]["occ"]
                    - session_metrics["TestPre"]["occ"]
                )
                / session_metrics["TestPre"]["occ"]
            )
            d_lat = (
                session_metrics["TestPost"]["lat"] - session_metrics["TestPre"]["lat"]
            )

            plt.suptitle(
                f"Spatial Trajectory Verification & Entry Entry Audit\n"
                f"Mouse: {mouse_name} | Group: {group_label}\n"
                f"Delta Occupancy: {d_occ:+.2f}% | Delta Latency: {d_lat:+.1f}s",
                fontsize=13,
                fontweight="bold",
                y=1.03,
            )
            plt.tight_layout()
            if save_path:
                os.makedirs(save_path, exist_ok=True)
                filename = f"trajectory_audit_{mouse_name}_{group_label}_{zone}_{max_duration}s"
                plt.savefig(
                    os.path.join(save_path, filename + ".png"),
                    dpi=300,
                    bbox_inches="tight",
                )
            plt.show()

    def plot_ev_behavior_correlation(
        self,
        winMS=100,
        task_phase="cond",
        zone: str = "Shock",
        num_sess: int = 2,
        subtask: Optional[str] = None,
        subsleep: Optional[str] = None,
        compute_type: str = "relative",
        model_name: str = "TheilSen",  # or Huber
        save_path=None,
    ):
        """Plots individual correlation lines per Group/manipe to observe differential

        impacts of manipulations on the EV vs Behavior relationship.
        """
        from scipy.stats import spearmanr

        df_corr = self.compute_ev_behavior_correlation(
            winMS=winMS,
            task_phase=task_phase,
            zone=zone,
            subtask=subtask,
            subsleep=subsleep,
            compute_type=compute_type,
            num_sess=num_sess,
        )

        if df_corr.empty or len(df_corr) < 3:
            print("Insufficient paired data found to calculate trends.")
            return

        # Initialize subplots
        fig, axs = plt.subplots(1, 4, figsize=(21, 7))

        # Get unique experimental manipulations (groups)
        unique_groups = df_corr["Group"].unique()

        # Define metrics to plot on the Y axes
        y_metrics = [
            "Delta_Occupancy",
            "Delta_Latency",
            "Delta_Thigmotaxis_Cond",
            "Delta_Thigmotaxis_Post",
        ]
        y_labels = [
            rf"{compute_type.capitalize()} $\Delta$ {zone.capitalize()} Zone Occupancy {'(Post - Pre %)' if compute_type == 'absolute' else '((Post - Pre) / Pre * 100%)'}",
            rf"$\Delta$ {zone.capitalize()} Entry Latency (Post - Pre sec)",
            r"$\Delta$ Thigmotaxis Cond (Cond - Pre)",
            r"$\Delta$ Thigmotaxis Post (Post - Cond)",
        ]

        # Loop over both behavioral metric axes
        for col_idx, metric in enumerate(y_metrics):
            ax = axs[col_idx]

            # 1. Base scatter plot colored cleanly by group using your palette
            sns.scatterplot(
                data=df_corr,
                x="EV",
                y=metric,
                hue="Group",
                palette=GROUPS_PALETTE,
                s=140,
                edgecolor="black",
                linewidth=1.2,
                alpha=0.85,
                ax=ax,
                legend=(col_idx == 0),  # Only draw legend on first plot
            )

            mouse_col = "Mouse" if "Mouse" in df_corr.columns else df_corr.columns[0]

            y_range = df_corr[metric].max() - df_corr[metric].min()
            y_offset = y_range * 0.02 if y_range > 0 else 0.1

            for _, row in df_corr.iterrows():
                ax.text(
                    x=row["EV"],
                    y=row[metric] + y_offset,
                    s=str(row[mouse_col]),
                    fontsize=8,
                    color="black",
                    alpha=0.75,
                    ha="center",
                    va="bottom",
                )
            # --------------------------------------

            text_box_lines = []

            from sklearn.linear_model import HuberRegressor, TheilSenRegressor

            for group in unique_groups:
                group_df = df_corr[df_corr["Group"] == group]

                # Check if group has enough sample variance to calculate a correlation line
                if len(group_df) < 3:
                    continue

                x_g = group_df["EV"].values
                y_g = group_df[metric].values

                rho, p_val = spearmanr(x_g, y_g)
                g_color = GROUPS_PALETTE.get(group, "black")

                X_fit = x_g.reshape(-1, 1)
                if model_name == "Huber":
                    model = HuberRegressor()
                elif model_name == "TheilSen":
                    model = TheilSenRegressor()
                else:
                    raise ValueError("Invalid model_name. Use 'Huber' or 'TheilSen'.")

                model.fit(X_fit, y_g)
                x_vals = np.linspace(x_g.min(), x_g.max(), 100).reshape(-1, 1)
                y_pred = model.predict(x_vals)

                ax.plot(
                    x_vals.flatten(),
                    y_pred,
                    color=g_color,
                    linewidth=2.5,
                )

                # Construct clean string for the statistics display box
                text_box_lines.append(f"{group}: $\\rho$ = {rho:.3f} (p = {p_val:.3f})")

            # Formatting labels and display markers
            ax.set_xlabel("Explained Variance (EV %)", fontsize=13, fontweight="bold")
            ax.set_ylabel(y_labels[col_idx], fontsize=13, fontweight="bold")
            ax.tick_params(labelsize=11)

            # Add descriptive statistical box in the corner
            ax.text(
                0.05,
                0.95,
                "\n".join(text_box_lines),
                transform=ax.transAxes,
                fontsize=11,
                verticalalignment="top",
                bbox=dict(
                    boxstyle="round,pad=0.5",
                    facecolor="white",
                    alpha=0.85,
                    edgecolor="gray",
                ),
            )

        # Put legend safely outside or standard internal positioning
        axs[0].legend(
            title="Experimental Group", title_fontsize=11, fontsize=10, loc="lower left"
        )

        plt.suptitle(
            f"Relationship between neural reactivations and {zone} behaviour (Phase: {task_phase.upper()} {subtask if subtask else ''} {subsleep if subsleep else ''}) | Num sess = {num_sess}",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        sns.despine()
        plt.tight_layout()

        if save_path:
            os.makedirs(save_path, exist_ok=True)
            filename = f"EV_behavior_group_corr_{task_phase}{'_' + subtask if subtask else ''}{'_' + subsleep if subsleep else ''}_{winMS}ms_{compute_type}_{model_name}_numSess_{num_sess}"
            fig.savefig(
                os.path.join(save_path, filename + ".png"),
                dpi=300,
                bbox_inches="tight",
            )
            fig.savefig(
                os.path.join(save_path, filename + ".svg"),
            )
        plt.show()

    def map_reactivation_space(self, session_dict, template_idx=0, bins=10):
        """Bins continuous 2D position space to map mean reactivation distribution profiles."""
        x_pos = session_dict["positions"]["x"]
        y_pos = session_dict["positions"]["y"]
        t_pos = session_dict["positions"]["time"]
        rs_tsd = session_dict["rs"][template_idx]

        pos_tsd = TsdFrame(t=t_pos, d=np.vstack([x_pos, y_pos]).T, columns=["x", "y"])

        # Grid allocation steps
        edges = np.linspace(0, 1, bins + 1)
        hab_map = np.zeros((bins, bins))
        cond_map = np.zeros((bins, bins))
        pre_epoch = session_dict["epochs"].get(
            "pre_test", session_dict["epochs"].get("pre")
        )

        for i in range(bins):
            for j in range(bins):
                # Spatial masking
                spatial_mask = (
                    (pos_tsd.values[:, 0] >= edges[i])
                    & (pos_tsd.values[:, 0] < edges[i + 1])
                    & (pos_tsd.values[:, 1] >= edges[j])
                    & (pos_tsd.values[:, 1] < edges[j + 1])
                )
                if not np.any(spatial_mask):
                    continue

                intervals_xy = (
                    Tsd(t=t_pos, d=spatial_mask.astype(bool))
                    .threshold(0.5, "above")
                    .time_support
                )

                # Extract mean RS values targeting this pixel coordinates frame
                hab_map[i, j] = np.nanmean(
                    rs_tsd.restrict(pre_epoch.intersect(intervals_xy)).values
                )
                cond_map[i, j] = np.nanmean(
                    rs_tsd.restrict(
                        session_dict["epochs"]["cond"].intersect(intervals_xy)
                    ).values
                )

        # Apply standard Gaussian smoothing matching MATLAB's smooth2a logic
        hab_map = gaussian_filter(np.nan_to_num(hab_map), sigma=0.8)
        cond_map = gaussian_filter(np.nan_to_num(cond_map), sigma=0.8)

        return hab_map, cond_map

    def plot_pca_master_results(
        self,
        winMS=100,
        match_winMS=None,
        template_period="cond",
        num_templates=1,
        save_path=None,
        session_data: Optional[dict] = None,
        spike_data: bool = True,
    ):
        """Executes computation loops and draws macro bar plots alongside 2D tracking matrices."""

        if session_data is None:
            pipe = AssemblyReactivationPipeline()
            if spike_data:
                session_data = pipe.compute_assembly_reactivation(
                    results_df=self.results_df,
                    winMS=winMS,
                    match_winMS=match_winMS,
                    template_period=template_period,
                    num_templates=num_templates,
                )
            else:
                session_data = pipe.compute_latent_assembly_reactivation(
                    results_df=self.results_df,
                    winMS=winMS,
                    match_winMS=match_winMS,
                    template_period=template_period,
                    num_templates=num_templates,
                )
        else:
            print("Using provided session_data for plotting.")
            winMS = session_data["winMS"]
            template_period = session_data["template"]

        if not session_data:
            print("No valid session matrices computed.")
            return

        unique_manipes = self.results_df.index.get_level_values("manipe").unique()

        for manipe in unique_manipes:
            bar_rows = []
            spatial_hab_list, spatial_cond_list = [], []
            print(f"looking at {manipe}")
            # Filter data for the current manipe
            # Loop to parse scalar summary statistics for category comparisons
            for s_key, data in session_data.items():
                if len(s_key.split("_")) < 2:
                    print(f"Skipping session key {s_key} due to unexpected format.")
                    continue
                if manipe.lower() not in s_key.lower():
                    continue

                print(f"adding {s_key} to summary")

                for t_idx in range(num_templates):
                    rs_tsd = data["rs"][t_idx]
                    epochs = data["epochs"]
                    rs_tsd = rs_tsd.restrict(epochs["mov"])
                    summary = data.get("summaries", {}).get(t_idx, {})

                    m_pre = np.nanmean(rs_tsd.restrict(epochs["pre_sleep_sws"]).values)
                    m_hab = np.nanmean(rs_tsd.restrict(epochs["pre_test"]).values)
                    m_cond = np.nanmean(rs_tsd.restrict(epochs["cond"]).values)
                    m_post = np.nanmean(
                        rs_tsd.restrict(epochs["post_sleep_sws"]).values
                    )

                    bar_rows.append(
                        {
                            "Session": s_key,
                            "Epoch": "PreSleep",
                            "Score": m_pre,
                            "Template": t_idx,
                        }
                    )
                    bar_rows.append(
                        {
                            "Session": s_key,
                            "Epoch": "FreeExplo",
                            "Score": m_hab,
                            "Template": t_idx,
                        }
                    )
                    bar_rows.append(
                        {
                            "Session": s_key,
                            "Epoch": "Learning",
                            "Score": m_cond,
                            "Template": t_idx,
                        }
                    )
                    bar_rows.append(
                        {
                            "Session": s_key,
                            "Epoch": "PostSleep",
                            "Score": m_post,
                            "Template": t_idx,
                        }
                    )
                    if summary:
                        for row in bar_rows[-4:]:
                            row.update(
                                {
                                    k: v
                                    for k, v in summary.items()
                                    if k
                                    in {
                                        "cond_minus_pre_test",
                                        "cond_minus_post_test",
                                        "sleep_delta",
                                        "cond_ripples",
                                        "cond_freeze",
                                        "cond_stim",
                                        "cond_move",
                                        "cond_no_ripples",
                                    }
                                }
                            )

                    # Map spatial elements
                    h_map, c_map = self.map_reactivation_space(
                        data, template_idx=t_idx, bins=20
                    )
                    spatial_hab_list.append(h_map)
                    spatial_cond_list.append(c_map)

            df_bars = pd.DataFrame(bar_rows)

            # Initialize multi-panel visualization framework
            fig = plt.figure(figsize=(18, 5))
            gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1, 1, 1])

            # Panel 1: Main Population Trend Bars
            ax0 = fig.add_subplot(gs[0])
            sns.barplot(
                data=df_bars,
                x="Epoch",
                y="Score",
                ax=ax0,
                palette=["#7F7F7F", "#C9E62F", "#E60000", "#000000"],
                alpha=0.7,
                edgecolor="black",
                linewidth=1.5,
                errorbar="se",
            )
            sns.stripplot(
                data=df_bars,
                x="Epoch",
                y="Score",
                ax=ax0,
                color="black",
                alpha=0.6,
                jitter=0.15,
                size=5,
            )
            ax0.set_ylabel("PC Reactivation Score", fontweight="bold")
            ax0.set_xlabel("")
            ax0.set_title("Global Assembly Reactivation Profile")
            pairs = [
                ("PreSleep", "FreeExplo"),
                ("FreeExplo", "Learning"),
                ("Learning", "PostSleep"),
                ("PreSleep", "PostSleep"),
            ]
            try:
                annotator = Annotator(ax0, pairs, data=df_bars, x="Epoch", y="Score")
                annotator.configure(
                    test="t-test_paired", text_format="star", loc="inside"
                )
                annotator.apply_and_annotate()
            except Exception as e:
                warn(f"Annotation failed: {e}. Continuing without annotations.")

            # Compute averaged matrices for 2D spatial layouts
            mean_hab_spatial = np.nanmean(np.array(spatial_hab_list), axis=0)
            mean_cond_spatial = np.nanmean(np.array(spatial_cond_list), axis=0)

            # Panel 2: 2D Hab Map
            ax1 = fig.add_subplot(gs[1])
            im1 = ax1.imshow(
                mean_hab_spatial.T, origin="lower", cmap="hot", extent=[0, 1, 0, 1]
            )
            ax1.set_title("Mean Score: Hab")
            plt.colorbar(im1, ax=ax1, shrink=0.7)

            # Panel 3: 2D Cond Map
            ax2 = fig.add_subplot(gs[2])
            im2 = ax2.imshow(
                mean_cond_spatial.T, origin="lower", cmap="hot", extent=[0, 1, 0, 1]
            )
            ax2.set_title("Mean Score: Cond")
            plt.colorbar(im2, ax=ax2, shrink=0.7)

            # Panel 4: 2D Differential Map (Cond - Hab Topology)
            ax3 = fig.add_subplot(gs[3])
            im3 = ax3.imshow(
                (mean_cond_spatial - mean_hab_spatial).T,
                origin="lower",
                cmap="jet",
                extent=[0, 1, 0, 1],
            )
            ax3.set_title(r"$\Delta$ Topology (Cond - Hab)")
            fig.suptitle(
                f"PCA reactivations for {manipe} (n = {len(spatial_hab_list) / num_templates:.0f} sessions, {num_templates} templates, {winMS=}ms, {template_period})",
            )
            plt.colorbar(im3, ax=ax3, shrink=0.7)

            sns.despine()
            plt.tight_layout()
            if save_path:
                os.makedirs(save_path, exist_ok=True)
                filename = f"pca_reactivation_summary_{template_period}_{winMS}ms_{'wLSpikeData' if spike_data else 'wLatentData'}_{manipe}_{winMS}ms"
                plt.savefig(
                    os.path.join(save_path, filename + ".png"),
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.savefig(
                    os.path.join(save_path, filename + ".svg"),
                )
            plt.show()

    def summarize_reactivation_by_condition(
        self,
        winMS=100,
        match_winMS=None,
        template_period="cond",
        num_templates=2,
        spike_data=True,
        session_data: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Return a compact dataframe comparing reactivation across groups and event windows."""
        if session_data is None:
            pipe = AssemblyReactivationPipeline()
            if spike_data:
                session_data = pipe.compute_assembly_reactivation(
                    results_df=self.results_df,
                    winMS=winMS,
                    match_winMS=match_winMS,
                    template_period=template_period,
                    num_templates=num_templates,
                )
            else:
                session_data = pipe.compute_latent_assembly_reactivation(
                    results_df=self.results_df,
                    winMS=winMS,
                    match_winMS=match_winMS,
                    template_period=template_period,
                    num_templates=num_templates,
                )
        else:
            winMS = session_data["winMS"]
            template_period = session_data["template"]

        rows = []
        for session_key, data in session_data.items():
            if len(session_key.split("_")) < 2 or not isinstance(data, dict):
                print(f"Skipping session key {session_key} due to unexpected format.")
                continue
            mouse_name, manipe = _parse_session_key(session_key)
            for t_idx in range(num_templates):
                summary = data.get("summaries", {}).get(t_idx, {})
                if not summary:
                    continue
                row = {
                    "Session": session_key,
                    "Mouse": mouse_name,
                    "Group": manipe,
                    "Template": t_idx,
                }
                row.update(summary)
                rows.append(row)

        return pd.DataFrame(rows)

    def plot_reactivation_condition_comparison(
        self,
        summary_df: Optional[pd.DataFrame] = None,
        winMS=100,
        template_period="cond",
        num_templates=2,
        spike_data=True,
        save_path: Optional[str] = None,
    ):
        """Plot a group-wise comparison of reactivation summaries across conditions."""
        if summary_df is None:
            summary_df = self.summarize_reactivation_by_condition(
                winMS=winMS,
                template_period=template_period,
                num_templates=num_templates,
                spike_data=spike_data,
            )

        if summary_df.empty:
            print("No reactivation summary data available.")
            return

        metric_candidates = [
            "cond_minus_pre_test",
            "cond_minus_post_test",
            "sleep_delta",
            "cond_ripples",
            "cond_freeze",
            "cond_stim",
            "cond_move",
            "cond_no_ripples",
        ]
        available_metrics = [
            col for col in metric_candidates if col in summary_df.columns
        ]
        if not available_metrics:
            print("No comparison metrics were found in the summary dataframe.")
            return

        fig, axes = plt.subplots(
            1, len(available_metrics), figsize=(5 * len(available_metrics), 6)
        )
        if len(available_metrics) == 1:
            axes = [axes]

        for ax, metric in zip(axes, available_metrics):
            sns.boxplot(
                data=summary_df,
                x="Group",
                y=metric,
                hue="Group",
                palette={
                    k: GROUPS_PALETTE.get(k, "#7F7F7F")
                    for k in summary_df["Group"].unique()
                },
                ax=ax,
                showfliers=False,
            )
            sns.stripplot(
                data=summary_df,
                x="Group",
                y=metric,
                hue="Group",
                palette={
                    k: GROUPS_PALETTE.get(k, "#7F7F7F")
                    for k in summary_df["Group"].unique()
                },
                ax=ax,
                dodge=False,
                size=5,
                alpha=0.7,
                legend=False,
            )
            ax.set_title(metric.replace("_", " ").title())
            ax.set_xlabel("Manipulation")
            ax.set_ylabel("Reactivation difference")
            ax.tick_params(axis="x", rotation=45)
            ax.legend().remove()

        fig.suptitle(
            f"Group-wise reactivation summaries ({template_period}, {winMS} ms)",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            fig.savefig(
                os.path.join(
                    save_path,
                    f"reactivation_condition_comparison_{template_period}_{winMS}ms.png",
                ),
                dpi=300,
                bbox_inches="tight",
            )
        plt.show()

    def plot_pc_cell_weights_and_spatial_fields(
        self, session_dict, pc_idx=0, phase="cond"
    ):
        """
        Reproduces Peyrache Fig 1a/c for the U-Maze:
        1. Sorts cells by their loading (weight) in PC `pc_idx`.
        2. Plots a sorted Peri-Shock PETH / Spatial Rate Map for all neurons.
        3. Plots the signed PC score across the linearized U-Maze track.
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        from scipy.ndimage import gaussian_filter1d

        weights = session_dict["eigenvectors"][:, pc_idx]  # [N_cells]
        q_tsd = session_dict.get("q_tsd", None)
        if q_tsd is None:
            mouse_name, group_label = split_mouse_manipe(session_dict["session_id"])
            results = (
                self.results_df.xs(
                    (mouse_name, group_label), level=("mouse_name", "manipe")
                )
                .iloc[0]
                .results
            )
            q_tsd = TsGroup(
                {
                    id: results.DataHelper.get_spike_data()[id]
                    for num, id in enumerate(session_dict["cell_ids"])
                }
            ).count(session_dict["match_winMS"] / 1000)

        q_tsd = q_tsd.restrict(session_dict["epochs"][phase])

        # 1. Sort cells by PC Weight (Descending: large positive to large negative)
        sort_idx = np.argsort(weights)[::-1]
        sorted_weights = weights[sort_idx]
        sorted_q = q_tsd.values[:, sort_idx]

        # 2. Compute Spatial Tuning / Linearized Rate Maps for Sorted Cells
        lin_pos = session_dict["positions"]["linear"]
        pos_time = session_dict["positions"]["time"]
        lin_pos_tsd = Tsd(pos_time, lin_pos)

        # Bin positions (0 = Shock Zone, 1 = Safe Zone)
        bins = np.linspace(0, 1, 50)
        bin_centers = (bins[:-1] + bins[1:]) / 2

        lin_tsd = lin_pos_tsd.interpolate(q_tsd, ep=session_dict["epochs"][phase])

        # Spatial rate map array: [N_cells, N_spatial_bins]
        spatial_rate_maps = np.zeros((len(sort_idx), len(bins) - 1))

        for i, cell_idx in enumerate(sort_idx):
            spk_counts = sorted_q[:, i]
            # Calculate mean firing rate per spatial bin
            bin_idx = np.digitize(lin_tsd.values, bins) - 1
            for b in range(len(bins) - 1):
                mask = bin_idx == b
                if np.any(mask):
                    spatial_rate_maps[i, b] = np.mean(spk_counts[mask])

            # Smooth spatial tuning curve
            spatial_rate_maps[i, :] = gaussian_filter1d(
                spatial_rate_maps[i, :], sigma=1.5
            )

        # --- PLOTTING ---
        fig, axs = plt.subplots(
            1, 3, figsize=(18, 8), gridspec_kw={"width_ratios": [0.5, 2, 2]}
        )

        # Panel A: PC Weights
        axs[0].barh(range(len(sorted_weights)), sorted_weights, color="black")
        axs[0].axvline(0, color="red", linestyle="--")
        axs[0].set_ylabel("Cells (Sorted by Weight)")
        axs[0].set_xlabel(f"Weight in PC {pc_idx + 1}")
        axs[0].invert_yaxis()

        # Panel B: Sorted Spatial Rate Maps (Peyrache Fig 1a analog)
        im = axs[1].imshow(
            spatial_rate_maps,
            aspect="auto",
            cmap="viridis",
            extent=[0, 1, len(sort_idx), 0],
        )
        axs[1].axvline(0.2, color="red", linestyle="--", label="Shock Zone Boundary")
        axs[1].set_xlabel("Linearized Position (0=Shock, 1=Safe)")
        axs[1].set_ylabel("Cells (Sorted by Weight)")
        axs[1].set_title(f"Cell Spatial Firing Sorted by PC {pc_idx + 1} Weight")
        plt.colorbar(im, ax=axs[1], label="Normalized Firing Rate")

        # Panel C: Signed PC Score vs Spatial Position (Peyrache Fig 1c analog)
        pc_score_tsd = session_dict["pc_scores"][pc_idx].restrict(
            session_dict["epochs"][phase]
        )

        # Average PC score across spatial bins
        mean_pc_score = np.zeros(len(bins) - 1)
        bin_idx = np.digitize(lin_tsd.values, bins) - 1
        for b in range(len(bins) - 1):
            mask = bin_idx == b
            if np.any(mask):
                mean_pc_score[b] = np.mean(pc_score_tsd.values[mask])

        axs[2].plot(bin_centers, mean_pc_score, color="purple", linewidth=2.5)
        axs[2].axhline(0, color="gray", linestyle="--")
        axs[2].axvline(0.2, color="red", linestyle="--", label="Shock Zone")
        axs[2].set_xlabel("Linearized Position (0=Shock, 1=Safe)")
        axs[2].set_ylabel(f"Mean Signed PC {pc_idx + 1} Score")
        axs[2].set_title("Assembly Reactivation Profile Across Track")

        sns.despine()
        plt.tight_layout()
        plt.show()

    def compute_assembly_zone_migration(
        self, winMS=100, match_winMS=None, template_period="cond", num_templates=1
    ):
        """Calculates the specific mean reactivation strength within each ZONEDEF arena

        sub-slice across Hab, Cond, and SWR periods to look for spatial re-tuning.
        """

        # 1. Compute the raw PCA continuous traces using our previous method
        pipe = AssemblyReactivationPipeline()
        session_data = pipe.compute_assembly_reactivation(
            results_df=self.results_df,
            winMS=winMS,
            match_winMS=match_winMS,
            template_period=template_period,
            num_templates=num_templates,
        )

        migration_rows = []

        for s_key, data in session_data.items():
            if len(s_key.split("_")) < 2:
                print(f"Skipping session key {s_key} due to unexpected format.")
                continue
            mouse_name, group_label = _parse_session_key(s_key)
            if (
                mouse_name is None
                or group_label is None
                or mouse_name
                not in self.results_df.index.get_level_values("mouse_name")
            ):
                print(f"Skipping session key {s_key} due to parsing issues.")
                continue

            for t_idx in range(num_templates):
                rs_tsd = data["rs"][t_idx]
                epochs = data["epochs"]

                # Align continuous RS values with actual coordinate positions
                pos_tsd = TsdFrame(
                    t=data["positions"]["time"],
                    d=np.vstack([data["positions"]["x"], data["positions"]["y"]]).T,
                )

                # 2. Iterate through your physical U-Maze zones
                for z_idx, zone_name in enumerate(ZONELABELS):
                    x_lim, y_lim = ZONEDEF[z_idx]

                    # Create a spatial interval mask where the mouse is physically inside this zone
                    in_zone_mask = (
                        (pos_tsd.values[:, 0] >= x_lim[0])
                        & (pos_tsd.values[:, 0] <= x_lim[1])
                        & (pos_tsd.values[:, 1] >= y_lim[0])
                        & (pos_tsd.values[:, 1] <= y_lim[1])
                    )

                    if not np.any(in_zone_mask):
                        continue

                    zone_intervals = (
                        Tsd(t=data["positions"]["time"], d=in_zone_mask.astype(int))
                        .threshold(0.5, "above")
                        .time_support
                    )

                    # 3. Calculate mean reactivation strength under different combined conditions
                    # Active exploration in this physical zone during Habituation
                    hab_zone_rs = np.nanmean(
                        rs_tsd.restrict(epochs["pre"].intersect(zone_intervals)).values
                    )

                    # Active exploration in this physical zone during Conditioning
                    cond_zone_rs = np.nanmean(
                        rs_tsd.restrict(epochs["cond"].intersect(zone_intervals)).values
                    )

                    # Micro-state intersection: SWRs that occur while the animal is awake on the maze inside this zone
                    awake_ripple_zone_rs = np.nanmean(
                        rs_tsd.restrict(
                            epochs["cond_ripples"].intersect(zone_intervals)
                        ).values
                    )

                    migration_rows.append(
                        {
                            "Mouse": mouse_name,
                            "Group": group_label,
                            "Template": t_idx,
                            "Zone": zone_name,
                            "RS_Hab": hab_zone_rs,
                            "RS_Cond": cond_zone_rs,
                            "RS_Awake_SWR": awake_ripple_zone_rs,
                        }
                    )

        return pd.DataFrame(migration_rows)

    def plot_assembly_migration(
        self,
        winMS=100,
        match_winMS=None,
        template_period="cond",
        df_mig: Optional[pd.DataFrame] = None,
    ):
        """Plots a comparison of assembly expression during Habituation vs Conditioning

        broken down by your physical ZONEDEF boundaries.
        """

        df_mig = self.compute_assembly_zone_migration(
            winMS=winMS, match_winMS=match_winMS, template_period=template_period
        )
        if df_mig.empty:
            print("No migration data compiled.")
            return

        # Reshape to long-form for clean comparison plotting
        df_melted = df_mig.melt(
            id_vars=["Mouse", "Group", "Zone"],
            value_vars=["RS_Hab", "RS_Cond"],
            var_name="Phase",
            value_name="Reactivation_Strength",
        )
        df_melted["Phase"] = df_melted["Phase"].map(
            {"RS_Hab": "Habituation", "RS_Cond": "Conditioning"}
        )

        # Plot the data
        g = sns.catplot(
            data=df_melted,
            x="Phase",
            y="Reactivation_Strength",
            hue="Group",
            col="Zone",
            kind="point",
            palette={
                k: GROUPS_PALETTE.get(k, "#7F7F7F") for k in df_melted["Group"].unique()
            },
            dodge=0.25,
            capsize=0.1,
            markers=list(["o", "s", "D", "X", "*"] * 3)[
                : len(df_melted["Group"].unique())
            ],
            linestyles=list(["-", "--", ":", "-.", ":"] * 3)[
                : len(df_melted["Group"].unique())
            ],
            errorbar="se",
            height=5,
            aspect=0.8,
        )

        g.set_axis_labels("", "Mean Reactivation Strength")
        g.set_titles("{col_name} Zone", weight="bold")
        plt.suptitle(
            f"Spatial Migration of PCA Assemblies ({template_period.upper()} Template)",
            y=1.05,
            fontsize=14,
            weight="bold",
        )
        plt.show()

    def plot_comprehensive_summary_matrix(
        self,
        winMS=100,
        num_sess: int = 2,
        row_configs: Optional[list] = None,
        save_path: Optional[str] = None,
    ):
        """Generates a multi-panel production figure matching the complete
        macro dashboard of group-specific boxplots and robust behavior regressions.
        """
        from scipy.stats import spearmanr, wilcoxon
        from sklearn.linear_model import TheilSenRegressor

        # Default configurations if none are provided
        if row_configs is None:
            row_configs = [
                {
                    "task_phase": "pre",
                    "subtask": "mov",
                    "pre_phase": "pre_sleep",
                    "post_phase": "post_sleep",
                    "subpre": None,
                    "subpost": None,
                    "label": "Free exploration\nbefore learning",
                },
                {
                    "task_phase": "cond",
                    "subtask": "mov",
                    "pre_phase": "pre_sleep",
                    "post_phase": "post_sleep",
                    "subpre": None,
                    "subpost": None,
                    "label": "Moving periods\nduring conditioning",
                },
                {
                    "task_phase": "cond",
                    "subtask": "ripples",
                    "pre_phase": "pre_sleep",
                    "post_phase": "post_sleep",
                    "subpre": None,
                    "subpost": None,
                    "label": "Ripples\nduring conditioning",
                },
            ]

        num_rows = len(row_configs)
        # Initialize figure layout dynamically based on the number of configs passed
        # squeeze=False ensures axs is always a 2D array, even if num_rows == 1
        fig, axs = plt.subplots(
            num_rows,
            4,
            figsize=(24, 5 * num_rows),
            sharex=False,
            sharey=False,
            squeeze=False,
        )

        for row_idx, cfg in enumerate(row_configs):
            # Fallback to "phase" key for backward compatibility with old hardcoded configs
            task_phase = cfg.get("task_phase", cfg.get("phase", "cond"))
            subtask = cfg.get("subtask", None)
            pre_phase = cfg.get("pre_phase", "pre_sleep")
            post_phase = cfg.get("post_phase", "post_sleep")
            subpre = cfg.get("subpre", None)
            subpost = cfg.get("subpost", None)
            label = cfg.get("label", f"{task_phase} {subtask or ''}")

            # ==========================================
            # COLUMNS 1 & 2: EV vs REV BOXPLOTS PER GROUP
            # ==========================================
            df_ev = self.compute_kudrimoti_variance(
                winMS=winMS,
                task_phase=task_phase,
                subtask=subtask,
                pre_phase=pre_phase,
                post_phase=post_phase,
                subpre=subpre,
                subpost=subpost,
            )

            if not df_ev.empty:
                df_melt = df_ev.melt(
                    id_vars=["Mouse", "Group"],
                    value_vars=["EV", "REV"],
                    var_name="Metric",
                    value_name="Percentage",
                )

                # Plot MFB/Control on Column 0, PAG/Aversive on Column 1
                for g_col_idx, group_name in enumerate(["MFB", "PAG"]):
                    ax_box = axs[row_idx, g_col_idx]
                    g_data = df_melt[df_melt["Group"] == group_name]

                    if not g_data.empty:
                        box_color = GROUPS_PALETTE.get(group_name, "#7F7F7F")

                        sns.boxplot(
                            data=g_data,
                            x="Metric",
                            y="Percentage",
                            ax=ax_box,
                            color=box_color,
                            width=0.4,
                            fliersize=0,
                            boxprops=dict(alpha=0.6),
                        )
                        sns.stripplot(
                            data=g_data,
                            x="Metric",
                            y="Percentage",
                            ax=ax_box,
                            color="black",
                            size=6,
                            jitter=0.15,
                            edgecolor="black",
                            linewidth=1,
                        )

                        # Calculate Wilcoxon Signed-Rank Test between EV and REV pairs
                        ev_vals = g_data[g_data["Metric"] == "EV"]["Percentage"].values
                        rev_vals = g_data[g_data["Metric"] == "REV"][
                            "Percentage"
                        ].values

                        if len(ev_vals) >= 3 and not np.all(ev_vals == rev_vals):
                            stat, p_w = wilcoxon(ev_vals, rev_vals)

                            # Standard alpha threshold string generation
                            sig_label = (
                                "***"
                                if p_w < 0.001
                                else "**"
                                if p_w < 0.01
                                else "*"
                                if p_w < 0.05
                                else "n.s."
                            )

                            # Annotate stats inside the boxplot window
                            ax_box.text(
                                0.5,
                                0.90,
                                f"Wilcoxon: {sig_label}\np = {p_w:.3f}",
                                transform=ax_box.transAxes,
                                fontsize=9,
                                ha="center",
                                bbox=dict(
                                    boxstyle="round,pad=0.2",
                                    facecolor="white",
                                    alpha=0.7,
                                ),
                            )

                    ax_box.set_title(
                        f"{label}\n({group_name})", fontsize=10, weight="bold"
                    )
                    ax_box.set_ylabel("% explained" if g_col_idx == 0 else "")
                    ax_box.set_xlabel("")
                    ax_box.set_ylim(-5, max(45, df_melt["Percentage"].max() + 5))

            # ==========================================
            # COLUMNS 3 & 4: GROUP-SPECIFIC CORRELATIONS
            # ==========================================
            df_corr = self.compute_ev_behavior_correlation(
                winMS=winMS,
                task_phase=task_phase,
                subtask=subtask,
                num_sess=num_sess,
                pre_phase=pre_phase,
                post_phase=post_phase,
                subpre=subpre,
                subpost=subpost,
                df_ev=df_ev,
            )

            if not df_corr.empty and len(df_corr) >= 3:
                metrics = ["Delta_Latency", "Delta_Occupancy"]
                y_labels = [
                    "Latency delta (Post-Pre sec)",
                    "Occupancy delta (Post-Pre %)",
                ]
                unique_groups = df_corr["Group"].unique()

                for m_idx, metric_name in enumerate(metrics):
                    ax_scat = axs[row_idx, 2 + m_idx]

                    # Base scatter colored by Group matching our earlier functions
                    sns.scatterplot(
                        data=df_corr,
                        x="EV",
                        y=metric_name,
                        hue="Group",
                        palette={
                            k: GROUPS_PALETTE.get(k, "#7F7F7F")
                            for k in df_corr["Group"].unique()
                        },
                        s=100,
                        edgecolor="black",
                        alpha=0.85,
                        ax=ax_scat,
                        legend=(row_idx == 0 and m_idx == 0),
                    )

                    text_box_lines = []

                    # Fit separate lines and calculate individual correlations per group
                    for group in unique_groups:
                        group_df = df_corr[df_corr["Group"] == group]

                        if len(group_df) < 3:
                            continue

                        x_g = group_df["EV"].values
                        y_g = group_df[metric_name].values

                        # Spearman stats per isolated configuration
                        rho, p_val = spearmanr(x_g, y_g)
                        g_color = GROUPS_PALETTE.get(group, "black")

                        # Apply Theil-Sen Robust Regression
                        try:
                            reg = TheilSenRegressor(random_state=42).fit(
                                x_g.reshape(-1, 1), y_g
                            )
                            x_line = np.linspace(x_g.min(), x_g.max(), 100).reshape(
                                -1, 1
                            )
                            y_line = reg.predict(x_line)
                            ax_scat.plot(
                                x_line.flatten(), y_line, color=g_color, linewidth=2.5
                            )
                        except Exception:
                            slope, intercept = np.polyfit(x_g, y_g, 1)
                            x_line = np.linspace(x_g.min(), x_g.max(), 100)
                            ax_scat.plot(
                                x_line,
                                slope * x_line + intercept,
                                color=g_color,
                                linewidth=1.5,
                                linestyle="--",
                            )

                        text_box_lines.append(
                            f"{group}: $\\rho$={rho:.2f} (p={p_val:.2f})"
                        )

                    # Annotate robust line metrics
                    ax_scat.text(
                        0.05,
                        0.95,
                        "\n".join(text_box_lines),
                        transform=ax_scat.transAxes,
                        fontsize=9,
                        verticalalignment="top",
                        bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"),
                    )

                    ax_scat.set_ylabel(y_labels[m_idx], fontweight="bold")

                    # Dynamically label X axis based on task config mapping
                    epoch_str = f"{task_phase.upper()} {subtask or ''}".strip()
                    ax_scat.set_xlabel(f"EV ({epoch_str} epoch %)")

        # Legend styling adjustments
        if axs[0, 2].get_legend() is not None:
            axs[0, 2].legend(loc="upper right", fontsize=8, title="Groups")

        sns.despine()
        plt.tight_layout()

        if save_path:
            # Determine if save_path is a full filename or just a directory
            root, ext = os.path.splitext(save_path)

            if ext.lower() in [".png", ".svg", ".pdf", ".jpg", ".jpeg"]:
                # It's a file path
                out_dir = os.path.dirname(save_path) or "."
                base_filename = os.path.basename(root)
            else:
                # It's a directory
                out_dir = save_path
                base_filename = f"comprehensive_summary_matrix_{winMS}ms"

            os.makedirs(out_dir, exist_ok=True)

            plt.savefig(
                os.path.join(out_dir, f"{base_filename}.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.savefig(
                os.path.join(out_dir, f"{base_filename}.svg"),
                bbox_inches="tight",
            )

        plt.show()

    def plot_spatial_similarity_summary(
        self,
        winMS=100,
        match_winMS=None,
        template_period="cond",
        num_templates=1,
        save_path: Optional[str] = None,
        session_data: Optional[dict] = None,
        spike_data: bool = True,
    ):
        """Generates a comprehensive multi-panel spatial topology dashboard matching
        the U-Maze activation maps, differential matrices, and cross-zone bar plots,
        filtered for MFB and PAG groups with group-specific occupancy tracking.
        """
        from scipy.ndimage import gaussian_filter

        # 1. Compute the raw PCA continuous traces using your existing method
        if session_data is None:
            pipe = AssemblyReactivationPipeline()
            if spike_data:
                session_data = pipe.compute_assembly_reactivation(
                    results_df=self.results_df,
                    winMS=winMS,
                    match_winMS=match_winMS,
                    template_period=template_period,
                    num_templates=num_templates,
                )
            else:
                session_data = pipe.compute_latent_assembly_reactivation(
                    results_df=self.results_df,
                    winMS=winMS,
                    match_winMS=match_winMS,
                    template_period=template_period,
                    num_templates=num_templates,
                )
        else:
            winMS = session_data["winMS"]
            template_period = session_data["template"]

        if not session_data:
            print("No valid session matrices computed.")
            return

        # Target only specified groups
        target_groups = ["MFB", "PAG"]

        # Initialize group-specific storage dictionaries
        group_spatial_hab = {g: [] for g in target_groups}
        group_spatial_cond = {g: [] for g in target_groups}
        group_occupancy_hab = {g: [] for g in target_groups}
        group_occupancy_cond = {g: [] for g in target_groups}

        zone_rows = []

        # 2. Iterate through sessions and group maps by manipulation type
        for s_key, data in session_data.items():
            if len(s_key.split("_")) < 2:
                print(f"Skipping session key {s_key} due to unexpected format.")
                continue
            mouse_name, group_label = _parse_session_key(s_key)
            if (
                mouse_name is None
                or group_label is None
                or mouse_name
                not in self.results_df.index.get_level_values("mouse_name")
            ):
                print(f"Skipping session key {s_key} due to parsing issues.")
                continue

            # Filter out non-target groups (e.g., Controls or other manipulations)
            if group_label not in target_groups:
                continue

            for t_idx in range(num_templates):
                rs_tsd = data["rs"][t_idx]
                epochs = data["epochs"]

                x_pos = data["positions"]["x"]
                y_pos = data["positions"]["y"]
                t_pos = data["positions"]["time"]
                pos_tsd = TsdFrame(
                    t=t_pos, d=np.vstack([x_pos, y_pos]).T, columns=["x", "y"]
                )

                # --- 2D Matrix Computations ---
                h_map, c_map = self.map_reactivation_space(
                    data, template_idx=t_idx, bins=20
                )
                group_spatial_hab[group_label].append(h_map)
                group_spatial_cond[group_label].append(c_map)

                # Compute behavioral occupancy density grids
                edges = np.linspace(0, 1, 21)
                h_occ, _, _ = np.histogram2d(
                    pos_tsd.restrict(epochs["pre"]).values[:, 0],
                    pos_tsd.restrict(epochs["pre"]).values[:, 1],
                    bins=edges,
                )
                c_occ, _, _ = np.histogram2d(
                    pos_tsd.restrict(epochs["cond"]).values[:, 0],
                    pos_tsd.restrict(epochs["cond"]).values[:, 1],
                    bins=edges,
                )

                group_occupancy_hab[group_label].append(
                    gaussian_filter(h_occ / (np.sum(h_occ) + 1e-12), sigma=0.8)
                )
                group_occupancy_cond[group_label].append(
                    gaussian_filter(c_occ / (np.sum(c_occ) + 1e-12), sigma=0.8)
                )

                # --- Discrete Zone Value Extractions ---
                for z_idx, zone_name in enumerate(ZONELABELS):
                    x_lim, y_lim = ZONEDEF[z_idx]

                    in_zone_mask = (
                        (pos_tsd.values[:, 0] >= x_lim[0])
                        & (pos_tsd.values[:, 0] <= x_lim[1])
                        & (pos_tsd.values[:, 1] >= y_lim[0])
                        & (pos_tsd.values[:, 1] <= y_lim[1])
                    )

                    if np.any(in_zone_mask):
                        zone_intervals = (
                            Tsd(t=data["positions"]["time"], d=in_zone_mask.astype(int))
                            .threshold(0.5, "above")
                            .time_support
                        )

                        hab_val = np.nanmean(
                            rs_tsd.restrict(
                                epochs["pre"].intersect(zone_intervals)
                            ).values
                        )
                        cond_val = np.nanmean(
                            rs_tsd.restrict(
                                epochs["cond"].intersect(zone_intervals)
                            ).values
                        )

                        zone_rows.append(
                            {
                                "Mouse": mouse_name,
                                "Group": group_label,
                                "Zone": zone_name,
                                "Delta_Score": cond_val - hab_val,
                            }
                        )

        df_zones = pd.DataFrame(zone_rows)
        if df_zones.empty:
            print("No valid target group data matched.")
            return

        # 3. Calculate Group-Specific Averages
        mean_maps = {}
        for g in target_groups:
            if len(group_spatial_hab[g]) > 0:
                mean_maps[g] = {
                    "spatial_diff": np.nanmean(np.array(group_spatial_cond[g]), axis=0)
                    - np.nanmean(np.array(group_spatial_hab[g]), axis=0),
                    "occupancy_diff": np.nanmean(
                        np.array(group_occupancy_cond[g]), axis=0
                    )
                    - np.nanmean(np.array(group_occupancy_hab[g]), axis=0),
                }

        # 4. Construct Multi-Panel Grid Layout (3 Rows x 3 Columns)
        # Column 0: MFB Neural/Behav Maps, Column 1: PAG Neural/Behav Maps, Column 2: Occupancy Deltas
        fig = plt.figure(figsize=(20, 16), facecolor="white")
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.2])

        heatmap_axes = []

        # --- ROW 0: Neural Assembly Reactivation Difference (Cond - Hab) ---
        for g_idx, g in enumerate(target_groups):
            ax = fig.add_subplot(gs[0, g_idx])
            heatmap_axes.append(ax)
            if g in mean_maps:
                im = ax.imshow(
                    mean_maps[g]["spatial_diff"].T,
                    origin="lower",
                    cmap="bwr",
                    extent=[0, 1, 0, 1],
                    vmin=-1.5,
                    vmax=1.5,
                )
                plt.colorbar(im, ax=ax, shrink=0.7, label=r"$\Delta$ Similarity")
            ax.set_title(
                rf"Neural Assembly $\Delta$ Matrix\n({g} Group)",
                weight="bold",
                fontsize=11,
            )

        # --- ROW 1: Behavioral Occupancy Difference (Cond - Hab) ---
        for g_idx, g in enumerate(target_groups):
            ax = fig.add_subplot(gs[1, g_idx])
            heatmap_axes.append(ax)
            if g in mean_maps:
                # Using 'bwr' or 'coolwarm' to capture areas of avoidance (blue) vs preference (red)
                im = ax.imshow(
                    mean_maps[g]["occupancy_diff"].T,
                    origin="lower",
                    cmap="bwr",
                    extent=[0, 1, 0, 1],
                )
                plt.colorbar(im, ax=ax, shrink=0.7, label=r"$\Delta$ Density")
            ax.set_title(
                rf"Behavioral Occupancy $\Delta$ Map\n({g} Group)",
                weight="bold",
                fontsize=11,
            )

        # --- ROW 2: Combined Downstream Quantitative Analysis Panels ---
        # Panel E: Consolidated Bar Plot across regions
        ax_e = fig.add_subplot(gs[2, 0:2])  # Spans across columns 0 and 1
        sns.barplot(
            data=df_zones,
            x="Zone",
            y="Delta_Score",
            hue="Group",
            order=ZONELABELS,
            palette={
                k: GROUPS_PALETTE.get(k, "#7F7F7F") for k in df_zones["Group"].unique()
            },
            edgecolor="black",
            linewidth=1.5,
            errorbar="se",
            alpha=0.85,
            ax=ax_e,
        )
        sns.stripplot(
            data=df_zones,
            x="Zone",
            y="Delta_Score",
            hue="Group",
            order=ZONELABELS,
            palette={
                k: GROUPS_PALETTE.get(k, "#7F7F7F") for k in df_zones["Group"].unique()
            },
            size=5,
            jitter=0.15,
            edgecolor="black",
            linewidth=0.8,
            alpha=0.7,
            dodge=True,
            ax=ax_e,
            legend=False,
        )
        ax_e.axhline(0, color="gray", linestyle="--", alpha=0.6)
        ax_e.set_title(
            r"E. Learning Effects: $\Delta$ Similarity Score across Zones",
            weight="bold",
            fontsize=12,
        )
        ax_e.set_ylabel(r"$\Delta$ Similarity Score (Cond - Hab)")
        ax_e.set_xlabel("")
        ax_e.set_xticklabels(ZONELABELS, rotation=15, ha="right")
        ax_e.legend(title="Group", loc="upper right")

        # Hide empty remaining grids or place customized schematic info
        for col in [2]:
            ax_hide = fig.add_subplot(gs[2, col])
            ax_hide.axis("off")

        # Formatting maps
        for ax in heatmap_axes:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])

        sns.despine(left=False, bottom=False)
        plt.tight_layout()
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            filename = f"spatial_similarity_summary_{template_period}_{winMS}ms_{'wSpikeData' if spike_data else 'wLatentData'}"
            plt.savefig(
                os.path.join(save_path, filename + ".png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.savefig(
                os.path.join(save_path, filename + ".svg"),
            )

        plt.show()

    def plot_advanced_diagnostics(
        self,
        all_session_data: Optional[Dict[str, Any]] = None,
        session_key: Optional[str] = None,
        calc_type: Optional[str] = None,
        max_templates_to_plot: int = 5,
        save_fig_path: Optional[str] = None,
        show: bool = True,
    ):
        """Plot scree/dimensional diagnostics and cell-type assembly loading weights.

        Parameters
        ----------
        all_session_data : dict, optional
            Output dictionary from AssemblyReactivationPipeline.
            If None, calls the pipeline on self.
        session_key : str, optional
            Specific session key (e.g. 'M1117MFB_MFB'). Defaults to the first session.
        calc_type : str, optional
            Extraction method override ('PCA', 'PCA_ICA', or 'ICA'). If None,
            reads the method directly from session metadata.
        max_templates_to_plot : int, default=5
            Maximum number of component weight stem plots to display per session.
        save_fig_path : str, optional
            Directory path to export generated figures.
        show : bool, default=True
            Whether to display figures interactively using plt.show().
        """
        import os

        import matplotlib.pyplot as plt
        import numpy as np
        import seaborn as sns

        # ----------------------------------------------------------------------
        # 1. Fallback & Session Validation
        # ----------------------------------------------------------------------
        if all_session_data is None:
            pipeline = AssemblyReactivationPipeline()
            all_session_data = pipeline.compute_assembly_reactivation(
                results_df=self.results_df
            )

        valid_keys = [
            k
            for k in all_session_data.keys()
            if k not in {"winMS", "template", "method"}
        ]
        if not valid_keys:
            print("No valid session data available for plotting.")
            return

        if session_key is None:
            session_key = valid_keys[0]
            print(f"No session key provided; using '{session_key}' as default.")

        if session_key not in all_session_data:
            print(f"Session '{session_key}' not found in provided data dictionary.")
            return

        data = all_session_data[session_key]
        weights = data.get("weights", np.array([]))
        n_labels = data.get("neuron_labels", [])
        n_types = data.get("neuron_types", np.array([]))
        stats = data.get("stats", {})

        # Determine extraction method automatically if not specified
        if calc_type is None:
            calc_type = data.get(
                "method", all_session_data.get("method", "PCA_ICA")
            ).upper()
        else:
            calc_type = calc_type.upper()

        if weights.ndim < 2 or weights.shape[1] == 0:
            print(
                f"No assembly weight components available for session '{session_key}'."
            )
            return

        num_templates = min(weights.shape[1], max_templates_to_plot)

        # ----------------------------------------------------------------------
        # 2. Plot 1: Scree Plot & Marchenko-Pastur Law Check (PCA / PCA_ICA)
        # ----------------------------------------------------------------------
        eigenvalues = stats.get("eigenvalues", np.array([]))
        if calc_type in {"PCA", "PCA_ICA"} and len(eigenvalues) > 0:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            x_idx = np.arange(1, len(eigenvalues) + 1)

            ax1.plot(
                x_idx,
                eigenvalues,
                "o-",
                color="#D95319",
                linewidth=1.5,
                label="Eigenvalues",
            )

            mp_lim = stats.get("marcenko_pastur", np.nan)
            if np.isfinite(mp_lim):
                ax1.axhline(
                    mp_lim,
                    color="#EDB119",
                    linestyle="--",
                    linewidth=1.5,
                    label="Marčenko-Pastur Bound",
                )

            shuff_lim = stats.get("shuffle_max", np.nan)
            if np.isfinite(shuff_lim) and shuff_lim != mp_lim:
                ax1.axhline(
                    shuff_lim,
                    color="#0072BD",
                    linestyle=":",
                    linewidth=1.5,
                    label="Surrogate Shuffle Max",
                )

            ax1.set_xlabel("Component Index", fontsize=10)
            ax1.set_ylabel("Eigenvalue Magnitude", fontsize=10)
            ax1.set_title(
                f"Manifold Dimensionality Diagnostic ({session_key} | {calc_type})",
                fontsize=11,
            )
            ax1.legend(frameon=False, fontsize=9)
            sns.despine(ax=ax1)
            plt.tight_layout()

            if save_fig_path:
                os.makedirs(save_fig_path, exist_ok=True)
                fig1.savefig(
                    f"{save_fig_path}/{session_key}_scree_diagnostic.png",
                    dpi=200,
                    bbox_inches="tight",
                )

            if show:
                plt.show()
            else:
                plt.close(fig1)

        # ----------------------------------------------------------------------
        # 3. Plot 2: Neuron Loading Weight Stem Diagrams
        # ----------------------------------------------------------------------
        color_map = {
            "pyramidal": "#76A92F",
            "interneuron": "#0072BA",
            "mua": "#D95319",
            "multiunit": "#D95319",
            "unclassified": "#7F7F7F",
        }

        for t_idx in range(num_templates):
            w_vector = weights[:, t_idx]
            x_indices = np.arange(len(w_vector))

            fig2, ax2 = plt.subplots(figsize=(12, 4))

            # Compute outlier threshold bounds (+/- 2 Standard Deviations)
            mu_w = np.nanmean(w_vector)
            std_w = np.nanstd(w_vector)
            th_upper = mu_w + 2 * std_w
            th_lower = mu_w - 2 * std_w

            # Group stems by cell type to produce a clean, non-duplicated legend
            legend_handles = {}
            for idx, cell_type in enumerate(n_types):
                c_type_str = str(cell_type).lower()

                color = "#7F7F7F"  # Default gray
                category_name = "Unclassified"

                for key, c_val in color_map.items():
                    if key in c_type_str:
                        color = c_val
                        category_name = key.capitalize()
                        break

                markerline, stemlines, _ = ax2.stem(
                    [x_indices[idx]],
                    [w_vector[idx]],
                    linefmt=color,
                    basefmt="gray",
                )
                plt.setp(markerline, color=color, markersize=5)
                plt.setp(stemlines, color=color, linewidth=1.2)

                if category_name not in legend_handles:
                    legend_handles[category_name] = markerline

            # Plot threshold limits
            ax2.axhline(
                th_upper,
                color="red",
                linestyle="--",
                alpha=0.7,
                label=r"$\pm 2\sigma$ Bound",
            )
            ax2.axhline(th_lower, color="red", linestyle="--", alpha=0.7)

            ax2.set_xticks(x_indices)
            ax2.set_xticklabels(n_labels, rotation=90, fontsize=6)

            # Highlight significant loading neurons on the X-axis in bold red
            xtick_labels = ax2.get_xticklabels()
            for idx, val in enumerate(w_vector):
                if np.isfinite(val) and (val >= th_upper or val <= th_lower):
                    xtick_labels[idx].set_color("red")
                    xtick_labels[idx].set_weight("bold")

            ax2.set_ylabel("Assembly Loading Weight", fontsize=10)
            ax2.set_title(
                f"{calc_type} Pattern #{t_idx + 1} Loading Weights ({session_key})",
                fontsize=11,
            )

            # Dynamic Y-Limits based on max weight values
            max_abs_w = np.nanmax(np.abs(w_vector)) if len(w_vector) > 0 else 0.5
            y_lim = max(0.55, max_abs_w * 1.15)
            ax2.set_ylim(-y_lim, y_lim)

            ax2.legend(
                handles=list(legend_handles.values()) + [ax2.get_lines()[0]],
                labels=list(legend_handles.keys()) + [r"$\pm 2\sigma$ Bound"],
                loc="upper right",
                frameon=False,
                fontsize=8,
            )

            sns.despine(ax=ax2)
            plt.tight_layout()

            if save_fig_path:
                os.makedirs(save_fig_path, exist_ok=True)
                fig2.savefig(
                    f"{save_fig_path}/{session_key}_{calc_type}_weights_comp_{t_idx + 1}.png",
                    dpi=200,
                    bbox_inches="tight",
                )

            if show:
                plt.show()
            else:
                plt.close(fig2)

    def plot_full_session_trace(
        self,
        all_session_data,
        session_key,
        template_idx=0,
        sigma_bins=2,
        high_weight_percentile=80,
        time_window=None,
        path=None,
    ):
        """Plots reactivation dynamics matching the classic 4-panel publication style (a-d).

        Parameters
        ----------
        all_session_data : dict
            Output dictionary from compute_assembly_reactivation.
        session_key : str
            Session identifier key.
        template_idx : int
            Index of the target template/PC component (0-indexed).
        sigma_bins : int
            Gaussian smoothing kernel width (set to 0 or None for raw signal).
        high_weight_percentile : float
            Percentile threshold to define high-weight neurons (e.g. 80 = top 20%).
        time_window : tuple or list, optional
            (start_time, end_time) in seconds to zoom in on a specific period.
        """

        from neuroencoders.utils.viz_params import EPOCHS_PALETTE

        if session_key not in all_session_data:
            print(f"Session key '{session_key}' not found.")
            return

        # Extract session data
        data = all_session_data[session_key]
        rs_tsd: Tsd = data["rs"][template_idx]
        q_tsd: Tsd = data.get("q_tsd", None)

        if q_tsd is None:
            mouse_name, group_label = split_mouse_manipe(session_key)
            results = (
                self.results_df.xs(
                    (mouse_name, group_label), level=("mouse_name", "manipe")
                )
                .iloc[0]
                .results
            )
            q_tsd = TsGroup(
                {
                    id: results.DataHelper.get_spike_data()[id]
                    for num, id in enumerate(data["cell_ids"])
                }
            ).count(data["match_winMS"] / 1000)
        eigenvectors = data.get("eigenvectors", None)
        epochs: Dict[str, IntervalSet] = data["epochs"]

        time_sec = rs_tsd.times("s")
        dt = np.median(np.diff(time_sec)) if len(time_sec) > 1 else 1.0

        if sigma_bins:
            smoothed_rs = gaussian_filter1d(rs_tsd.values, sigma=sigma_bins)
        else:
            smoothed_rs = rs_tsd.values

        if time_window is not None:
            t_start, t_end = time_window

        if q_tsd is not None:
            # Compute Firing Rates (Hz)
            total_cells = q_tsd.shape[1]
            fr_all = np.mean(q_tsd.values, axis=1) / dt

            if eigenvectors is not None:
                # 1. Separate High-Weight Cells vs. Population
                pc_weights = eigenvectors[:, template_idx]
                weight_thresh = np.percentile(
                    np.abs(pc_weights), high_weight_percentile
                )
                high_weight_mask = np.abs(pc_weights) >= weight_thresh
                num_hw_cells = int(np.sum(high_weight_mask))

                if num_hw_cells > 0:
                    fr_high_weight = (
                        np.mean(q_tsd.values[:, high_weight_mask], axis=1) / dt
                    )
                    fr_low_weight = (
                        np.mean(q_tsd.values[:, ~high_weight_mask], axis=1) / dt
                    )
                else:
                    fr_high_weight = fr_all
                    fr_low_weight = fr_all
            else:
                fr_high_weight = fr_all
                fr_low_weight = fr_all
                num_hw_cells = total_cells

            # Optional Smoothing
            if sigma_bins:
                smoothed_fr_hw = gaussian_filter1d(fr_high_weight, sigma=sigma_bins)
                smoothed_fr_lw = gaussian_filter1d(fr_low_weight, sigma=sigma_bins)
                smoothed_fr_all = gaussian_filter1d(fr_all, sigma=sigma_bins)
            else:
                smoothed_fr_hw = fr_high_weight
                smoothed_fr_lw = fr_low_weight
                smoothed_fr_all = fr_all

        # 2. Extract SPWR timestamps
        ripples = epochs.get("ripples", None)
        rip_centers = []
        if ripples is not None and len(ripples) > 0:
            rip_centers = (ripples.start + ripples.end) / 2.0

        # 3. Apply Time Window Mask (if zoomed view is specified)
        if time_window is not None:
            t_start, t_end = time_window
            time_mask = (time_sec >= t_start) & (time_sec <= t_end)
            time_sec = time_sec[time_mask]
            smoothed_rs = smoothed_rs[time_mask]
            if q_tsd is not None:
                smoothed_fr_hw = smoothed_fr_hw[time_mask]
                smoothed_fr_lw = smoothed_fr_lw[time_mask]
                smoothed_fr_all = smoothed_fr_all[time_mask]

            if len(rip_centers) > 0:
                rip_centers = rip_centers[
                    (rip_centers >= t_start) & (rip_centers <= t_end)
                ]

        # 4. Construct 4-Panel Stacked Figure Layout
        fig, axes = plt.subplots(
            5 if q_tsd is not None else 2,
            1,
            figsize=(12, 6),
            sharex=True,
            gridspec_kw={
                "height_ratios": [2.2, 0.6, 1.6, 1.6, 1.6]
                if q_tsd is not None
                else [2.5, 0.8]
            },
        )
        ax_a, ax_b, ax_c, ax_d, ax_e = (
            axes if q_tsd is not None else (axes[0], axes[1], None, None)
        )

        # --- Panel (a): Reactivation Strength ---
        ax_a.plot(time_sec, smoothed_rs, color="black", linewidth=0.9)
        ax_a.set_ylabel("React. strength", fontsize=10)
        ax_a.text(
            -0.04,
            0.92,
            "a",
            transform=ax_a.transAxes,
            fontsize=15,
            fontweight="bold",
        )
        ax_a.spines["top"].set_visible(False)
        ax_a.spines["right"].set_visible(False)

        to_legend = {}
        for epoch_name, interval in epochs.items():
            if len(interval) > 0:
                for start, stop in zip(interval.start, interval.end):
                    if time_window is not None and (stop < t_start or start > t_end):
                        continue
                    color = EPOCHS_PALETTE.get(epoch_name, None)
                    if color is None:
                        continue
                    start = max(start, t_start) if time_window is not None else start
                    stop = min(stop, t_end) if time_window is not None else stop
                    ax_a.axvspan(
                        start,
                        stop,
                        color=color,
                        alpha=0.15 if "sleep" in epoch_name else 0.1,
                    )
                    to_legend[epoch_name] = color

        for k, v in to_legend.items():
            ax_a.plot([], [], color=v, alpha=0.3, label=k.upper(), linewidth=6)

        ax_a.legend()

        # --- Panel (b): SPWR Occurrences ---
        if len(rip_centers) > 0:
            ax_b.eventplot(
                rip_centers,
                colors="crimson",
                lineoffsets=0.5,
                linelengths=0.85,
                linewidths=1.2,
            )
        ax_b.set_yticks([])
        ax_b.set_ylim(0, 1)
        ax_b.text(
            -0.04,
            0.35,
            "b",
            transform=ax_b.transAxes,
            fontsize=15,
            fontweight="bold",
        )
        ax_b.text(
            0.002,
            0.3,
            "SPWRs",
            transform=ax_b.transAxes,
            color="crimson",
            fontweight="bold",
            fontsize=10,
        )
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        ax_b.spines["left"].set_visible(False)
        ax_b.spines["bottom"].set_visible(False)

        if q_tsd is not None and ax_c is not None and ax_d is not None:
            # --- Panel (c): High-Weight Cells Firing Rate ---
            ax_c.plot(time_sec, smoothed_fr_hw, color="#2b5c8f", linewidth=0.9)
            ax_c.text(
                -0.04,
                0.92,
                "c",
                transform=ax_c.transAxes,
                fontsize=15,
                fontweight="bold",
            )
            ax_c.text(
                0.005,
                0.72,
                f"High weight cells\n(n={num_hw_cells})",
                transform=ax_c.transAxes,
                color="#2b5c8f",
                fontweight="bold",
                fontsize=10,
            )
            ax_c.spines["top"].set_visible(False)
            ax_c.spines["right"].set_visible(False)

            # --- Panel (d): All Cells Firing Rate ---
            ax_d.plot(time_sec, smoothed_fr_lw, color="#555555", linewidth=0.9)
            ax_d.set_xlabel("Time (s)", fontsize=11)
            ax_d.text(
                -0.04,
                0.92,
                "d",
                transform=ax_d.transAxes,
                fontsize=15,
                fontweight="bold",
            )
            ax_d.text(
                0.005,
                0.72,
                f"Low Weight cells\n(n={total_cells - num_hw_cells})",
                transform=ax_d.transAxes,
                color="#555555",
                fontweight="bold",
                fontsize=10,
            )
            ax_d.spines["top"].set_visible(False)
            ax_d.spines["right"].set_visible(False)

            # --- Panel (e): All Cells Firing Rate ---
            ax_e.plot(time_sec, smoothed_fr_all, color="black", linewidth=0.9)
            ax_e.set_xlabel("Time (s)", fontsize=11)
            ax_e.text(
                -0.04,
                0.92,
                "e",
                transform=ax_e.transAxes,
                fontsize=15,
                fontweight="bold",
            )
            ax_e.text(
                0.005,
                0.72,
                f"All cells\n(n={total_cells})",
                transform=ax_e.transAxes,
                color="black",
                fontweight="bold",
                fontsize=10,
            )
            ax_e.spines["top"].set_visible(False)
            ax_e.spines["right"].set_visible(False)

            # Align labels & formatting
            fig.align_ylabels([ax_a, ax_c, ax_d, ax_e])
        plt.subplots_adjust(hspace=0.25)
        plt.tight_layout()
        if path is not None:
            os.makedirs(path, exist_ok=True)
            plt.savefig(
                os.path.join(path, f"full_session_trace_{session_key}.png"),
                dpi=300,
                bbox_inches="tight",
            )
        plt.show()

    def plot_cell_activity_around_events(
        self,
        all_session_data,
        session_key,
        event_type="ripples",  # "ripples", "delta", or "spindles"
        epoch="cond",  # e.g., "cond", "pre_sleep_sws", "post_sleep_sws", or IntervalSet
        max_events=4,  # Maximum number of top events to display
        max_to_load=100,  # Maximum number of events to consider for selection
        num_pcs=2,  # Number of PCs to overlay
        top_cells_per_pc=10,  # Top N cells highlighted per PC
        peth_window=(-0.25, 0.25),  # Temporal window around event center (seconds)
        figsize=(14, 9),
    ):
        """Generates multi-event alignment panels (Ripples, Delta Waves, or Spindles).

        Restricts event detection to a specific epoch, selects the top `max_events` highest
        amplitude events, overlays Reactivation Strength (RS) traces for multiple PCs, and
        plots top contributing cells grouped sequentially by PC (cells can appear twice if
        in top N for multiple PCs).
        """
        from matplotlib import gridspec

        if session_key not in all_session_data:
            print(f"Session '{session_key}' not found in all_session_data.")
            return

        winMS = all_session_data["winMS"]
        match_winMS = all_session_data["match_winMS"]
        template = all_session_data["template"]
        method = all_session_data["method"]

        mouse_name, manipe = session_key.rsplit("_", 1)
        try:
            df = self.results_df.xs(mouse_name, level="mouse_name").xs(
                manipe, level="manipe"
            )
        except KeyError:
            df = self.results_df[
                (self.results_df["mouse_name"] == mouse_name)
                & (self.results_df["manipe"] == manipe)
            ]

        if df.empty:
            print(f"Session data for {session_key} not found in results_df.")
            return

        results: Mouse_Results = df.iloc[0].results
        session_data = all_session_data[session_key]

        # 2. Extract spike trains and dynamic LFP / Events
        spike_group = TsGroup(
            {
                num: results.DataHelper.get_spike_data()[id]
                for num, id in enumerate(session_data["cell_ids"])
            }
        )

        try:
            if event_type.lower() == "ripples":
                lfp = results.DataHelper.get_lfp_data(
                    channel_type="ripple", network_path=results.network_path
                )
                events_epoch = session_data["epochs"]["ripples"]
            elif event_type.lower() == "delta":
                lfp = results.DataHelper.get_lfp_data(
                    channel_type="delta", network_path=results.network_path
                )
                events_epoch = results.DataHelper.get_delta_epochs(
                    network_path=results.network_path
                )
            elif event_type.lower() == "spindles":
                lfp = results.DataHelper.get_lfp_data(
                    channel_type="spindle", network_path=results.network_path
                )
                events_epoch = results.DataHelper.get_spindle_epochs(
                    network_path=results.network_path
                )
            elif event_type.lower() == "stim":
                lfp = results.DataHelper.get_lfp_data(
                    channel_type="ripple", network_path=results.network_path
                )
                events_epoch = results.DataHelper.get_stim_epochs()
            else:
                raise ValueError("event_type must be 'ripples', 'delta', or 'spindles'")
        except Exception as e:
            print(
                f"Could not load LFP/Epochs for event type '{event_type}': {e}. Defaulting to ripples."
            )
            lfp = results.DataHelper.get_lfp_data(channel_type="ripple")
            events_epoch = session_data["epochs"]["ripples"]
            event_type = "ripples"

        # 3. Restrict events to target epoch
        if epoch is not None:
            if isinstance(epoch, str):
                if epoch in session_data["epochs"]:
                    target_ep = session_data["epochs"][epoch]
                else:
                    target_ep, _ = results.get_epoch_interval(epoch)
            elif isinstance(epoch, IntervalSet):
                target_ep = epoch
            else:
                raise ValueError(
                    "epoch_to_restrict must be a string key or IntervalSet"
                )

            events_epoch = events_epoch.intersect(target_ep)

        if len(events_epoch) == 0:
            print(f"No {event_type} events found during epoch restriction '{epoch}'.")
            return

        # 4. Calculate peak amplitude per event and cap at `max_events`
        event_amplitudes = []
        event_centers = []

        for i, (start, end) in enumerate(zip(events_epoch.start, events_epoch.end)):
            if i >= max_to_load:
                break
            center = start
            window = IntervalSet(
                start=center + peth_window[0], end=center + peth_window[1]
            )
            lfp_win = lfp.restrict(window)
            if len(lfp_win) > 0:
                amp = np.max(np.abs(lfp_win.values))
                event_amplitudes.append(amp)
                event_centers.append(center)

        if not event_centers:
            print(
                f"No valid LFP segments found during {event_type} in specified epoch."
            )
            return

        # Sort events by peak LFP amplitude descending and select top `max_events`
        top_event_indices = np.argsort(event_amplitudes)[::-1][:max_events]
        selected_centers = [event_centers[i] for i in top_event_indices]
        num_selected_events = len(selected_centers)

        # 5. Build raster rows: Sequential PC groups (Top N cells per PC, permitting duplicates)
        valid_cell_ids = list(spike_group.keys())
        weights_matrix = session_data.get("weights", session_data.get("eigenvectors"))
        pc_colors = ["#D95319", "#77AC30", "#0072BD", "#7E2F8E"]

        raster_rows = []  # List of tuples: (orig_cell_idx, color, linewidth)
        top_cell_indices_set = set()

        for pc_i in range(min(num_pcs, weights_matrix.shape[1])):
            weights_pc = np.abs(weights_matrix[:, pc_i])
            top_indices = np.argsort(weights_pc)[::-1][:top_cells_per_pc]
            color = pc_colors[pc_i % len(pc_colors)]

            for idx in top_indices:
                raster_rows.append((idx, color, 1.3))
                top_cell_indices_set.add(idx)

        # Add remaining cells that were not in top_cells for any PC
        all_indices = list(range(len(valid_cell_ids)))
        for idx in all_indices:
            if idx not in top_cell_indices_set:
                raster_rows.append((idx, "#808080", 0.6))

        # 6. Build multi-panel figure across selected events
        fig = plt.figure(figsize=figsize)
        outer_gs = gridspec.GridSpec(1, num_selected_events, wspace=0.25)

        for ev_idx, center_time in enumerate(selected_centers):
            window_ep = IntervalSet(
                start=center_time + peth_window[0],
                end=center_time + peth_window[1],
            )

            inner_gs = gridspec.GridSpecFromSubplotSpec(
                3,
                1,
                subplot_spec=outer_gs[ev_idx],
                height_ratios=[1, 0.8, 2.2],
                hspace=0.12,
            )

            # --- PANEL A: Reactivation Strength (RS) Overlay ---
            ax_rs = fig.add_subplot(inner_gs[0])
            for pc_i in range(min(num_pcs, len(session_data["rs"]))):
                rs_tsd = session_data["rs"][pc_i]
                rs_win = rs_tsd.restrict(window_ep)
                t_rs = rs_win.times() - center_time
                v_rs = rs_win.values

                ax_rs.plot(
                    t_rs,
                    v_rs,
                    color=pc_colors[pc_i % len(pc_colors)],
                    linewidth=1.5,
                    label=f"PC {pc_i + 1}",
                )

            ax_rs.axvline(0, color="gray", linestyle="--", alpha=0.6)
            ax_rs.set_xlim(peth_window)
            ax_rs.set_xticks([])
            if ev_idx == 0:
                ax_rs.set_ylabel("Reactivation\nStrength")
                ax_rs.legend(loc="upper right", fontsize=8)
            ax_rs.set_title(f"Event #{ev_idx + 1} ({center_time:.2f}s)", fontsize=10)
            ax_rs.spines["top"].set_visible(False)
            ax_rs.spines["right"].set_visible(False)

            # --- PANEL B: Filtered LFP Trace ---
            ax_lfp = fig.add_subplot(inner_gs[1])
            lfp_win = lfp.restrict(window_ep)
            t_lfp = lfp_win.times() - center_time
            v_lfp = lfp_win.values

            ax_lfp.plot(t_lfp, v_lfp, color="black", linewidth=0.8)
            ax_lfp.axvline(0, color="gray", linestyle="--", alpha=0.6)
            ax_lfp.set_xlim(peth_window)
            ax_lfp.set_xticks([])
            if ev_idx == 0:
                ax_lfp.set_ylabel(f"LFP ({event_type.capitalize()})")
            ax_lfp.spines["top"].set_visible(False)
            ax_lfp.spines["right"].set_visible(False)

            # --- PANEL C: Color-Coded Spike Raster (PC Grouped) ---
            ax_raster = fig.add_subplot(inner_gs[2])

            for y_pos, (orig_cell_idx, color, linewidth) in enumerate(raster_rows):
                cell_id = valid_cell_ids[orig_cell_idx]
                cell_spikes = spike_group[cell_id].restrict(window_ep)

                if len(cell_spikes) > 0:
                    t_spikes = cell_spikes.times() - center_time
                    ax_raster.vlines(
                        t_spikes,
                        y_pos - 0.4,
                        y_pos + 0.4,
                        color=color,
                        linewidth=linewidth,
                    )

            ax_raster.axvline(0, color="gray", linestyle="--", alpha=0.6)
            ax_raster.set_xlim(peth_window)
            ax_raster.set_ylim(-1, len(raster_rows))
            ax_raster.invert_yaxis()
            ax_raster.set_xlabel("Time from Center (s)")
            if ev_idx == 0:
                ax_raster.set_ylabel("Cell Rows (PC Top 10 → Non-Top)")
            ax_raster.spines["top"].set_visible(False)
            ax_raster.spines["right"].set_visible(False)

        plt.suptitle(
            f"{session_key} | Multi-PC Activity Aligned to {event_type.capitalize()} ({epoch}, {template=}, {method=}, {winMS}ms for {match_winMS})",
            fontsize=12,
            y=0.98,
        )
        plt.tight_layout()
        plt.show()

    def plot_component_event_figure(
        self,
        all_session_data,
        session_key,
        event_type="ripples",  # "stim", "ripples", "delta", or "spindles"
        epoch="cond",  # e.g., "cond", "pre_sleep_sws", "post_sleep_sws", or IntervalSet
        peth_window=(-3.0, 6.0),
        bin_size=0.05,
        max_components=10,
        figsize=(14, 10),
        save_path=None,
    ):
        """Generates a publication-style multi-panel figure for EACH principal component (PC)

        found in the session data, aligned to stimulation onset.

        Panel (a): Cell PETHs aligned to stim onset, sorted and colored by PC weight.
        Panel (b): Scree plot of eigenvalues with Marchenko-Pastur theoretical cutoff.
        Panel (c): Trial-by-trial PC score dynamics (Heatmap across trials).
        """
        import matplotlib.cm as cm

        if session_key not in all_session_data:
            print(f"Session key '{session_key}' not found.")
            return

        data = all_session_data[session_key]
        q_tsd = data.get("q_tsd", None)
        if q_tsd is None:
            mouse_name, group_label = split_mouse_manipe(session_key)
            results = (
                self.results_df.xs(
                    (mouse_name, group_label), level=("mouse_name", "manipe")
                )
                .iloc[0]
                .results
            )
            q_tsd = TsGroup(
                {
                    id: results.DataHelper.get_spike_data()[id]
                    for num, id in enumerate(data["cell_ids"])
                }
            ).count(data["match_winMS"] / 1000)

        eigenvectors = data["eigenvectors"]  # shape (N_cells, N_components)
        eigenvalues = data["stats"]["eigenvalues"]  # shape (N_components,)
        pc_scores = data["pc_scores"]  # dict: {pc_idx: Tsd}
        winMS = all_session_data["winMS"]
        match_winMS = all_session_data["match_winMS"]

        # 1. Fetch Stimulus Onset Timestamps
        results = data.get("results", None)
        if results is None:
            name_mouse = session_key.rsplit("_", 1)[0]
            manipe = session_key.rsplit("_", 1)[1]
            results = (
                self.results_df.xs(name_mouse, level="mouse_name")
                .xs(manipe, level="manipe")
                .iloc[0]
                .results
            )
        try:
            if event_type.lower() == "ripples":
                events_epoch = data["epochs"]["ripples"]
            elif event_type.lower() == "delta":
                events_epoch = results.DataHelper.get_delta_epochs(
                    network_path=results.network_path
                )
            elif event_type.lower() == "spindles":
                events_epoch = results.DataHelper.get_spindle_epochs(
                    network_path=results.network_path
                )
            elif event_type.lower() == "stim":
                events_epoch = results.DataHelper.get_stim_epochs()
            else:
                raise ValueError("event_type must be 'ripples', 'delta', or 'spindles'")
        except Exception as e:
            print(
                f"Could not load LFP/Epochs for event type '{event_type}': {e}. Defaulting to ripples."
            )
            events_epoch = data["epochs"]["ripples"]
            event_type = "ripples"

        if isinstance(epoch, str):
            if epoch in data["epochs"]:
                target_ep = data["epochs"][epoch]
            else:
                target_ep, _ = results.get_epoch_interval(epoch)
            events_epoch = events_epoch.intersect(target_ep)
        elif isinstance(epoch, IntervalSet):
            events_epoch = events_epoch.intersect(epoch)
        else:
            raise ValueError("epoch must be a string key or IntervalSet")

        events_start = np.array(events_epoch.start)

        if len(events_start) == 0:
            print(f"No {event_type} events found in {session_key}.")
            return

        # 2. Setup Dimensions & Marchenko-Pastur Theoretical Upper Bound
        n_bins_total, n_cells = q_tsd.values.shape
        n_components = eigenvectors.shape[1]

        # Marchenko-Pastur law: lambda_max = (1 + sqrt(N / B))^2
        lambda_max = (1.0 + np.sqrt(n_cells / float(n_bins_total))) ** 2

        # Relative time axis for PETHs
        time_rel = np.arange(peth_window[0], peth_window[1], bin_size)
        n_peth_bins = len(time_rel)

        # 3. Compute Per-Cell PETHs centered on Stim Onset (Hz)
        dt = np.median(np.diff(q_tsd.index))
        spikes_hz = q_tsd.values / dt  # (B, N)
        tsd_times = q_tsd.index

        cell_peths = np.zeros((n_cells, n_peth_bins))

        for k, t_event in enumerate(events_start):
            t_target = t_event + time_rel
            idx_bins = np.searchsorted(tsd_times, t_target)
            idx_bins = np.clip(idx_bins, 0, n_bins_total - 1)
            cell_peths += spikes_hz[idx_bins, :].T

        cell_peths /= len(events_start)  # Average across trials (N_cells, N_peth_bins)

        # 4. Generate Figure for EACH Principal Component
        for pc_idx in range(min(n_components, max_components)):
            if pc_idx > 0 and eigenvalues[pc_idx] < 0.9 * lambda_max:
                warn(
                    f"PC {pc_idx + 1} eigenvalue below Marčenko-Pastur threshold ({eigenvalues[pc_idx]:.3f} vs {lambda_max:.3f}); skipping visualization."
                )
                break  # Skip PCs below the Marčenko-Pastur threshold

            weights = eigenvectors[:, pc_idx]
            sorted_cell_idx = np.argsort(weights)  # Ascending/Descending weight sort

            score_tsd = pc_scores[pc_idx]
            score_vals = score_tsd.values
            score_times = score_tsd.index

            # Build Trial-by-Trial PC Score Matrix: (N_trials, N_peth_bins)
            trial_scores = np.zeros((len(events_start), n_peth_bins))
            for k, t_event in enumerate(events_start):
                t_target = t_event + time_rel
                idx_bins = np.searchsorted(score_times, t_target)
                idx_bins = np.clip(idx_bins, 0, len(score_vals) - 1)
                trial_scores[k, :] = score_vals[idx_bins]

            # Initialize Grid Layout
            fig = plt.figure(figsize=figsize)
            gs = fig.add_gridspec(
                2,
                2,
                width_ratios=[1.2, 1.8],
                height_ratios=[1, 2.2],
                hspace=0.3,
                wspace=0.25,
            )

            ax_a = fig.add_subplot(gs[:, 0])  # Left: Stacked sorted cell PETHs
            ax_b = fig.add_subplot(gs[0, 1])  # Top Right: Eigenvalue Scree Plot
            ax_c = fig.add_subplot(
                gs[1, 1]
            )  # Bottom Right: Trial-by-Trial Score Heatmap

            # --- PANEL (a): Cell PETHs Sorted by PC Weight ---
            cmap = cm.get_cmap("jet")
            w_min, w_max = np.min(weights), np.max(weights)
            norm_weights = (
                (weights - w_min) / (w_max - w_min + 1e-12)
                if w_max != w_min
                else np.zeros_like(weights)
            )

            y_offset = 0
            y_step = np.percentile(cell_peths, 95) * 0.8 + 1e-3

            for rank, c_idx in enumerate(sorted_cell_idx):
                peth_trace = cell_peths[c_idx, :]
                color = cmap(norm_weights[c_idx])
                ax_a.plot(
                    time_rel,
                    peth_trace + y_offset,
                    color=color,
                    linewidth=0.8,
                    alpha=0.9,
                )
                ax_a.fill_between(
                    time_rel,
                    y_offset,
                    peth_trace + y_offset,
                    color=color,
                    alpha=0.25,
                )
                y_offset += y_step

            ax_a.axvline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.8)
            ax_a.set_xlabel(
                f"Time from {event_type.capitalize()} Onset (s)", fontsize=10
            )
            ax_a.set_ylabel("Cells (Sorted by PC Weight)", fontsize=10)
            ax_a.set_title(
                f"a  Cell PETHs (PC {pc_idx + 1} Weights)",
                fontweight="bold",
                loc="left",
            )
            ax_a.set_yticks([])
            ax_a.set_xlim(peth_window[0], peth_window[1])
            sns.despine(ax=ax_a, left=True)

            # Colorbar overlay for Panel (a)
            sm = cm.ScalarMappable(
                cmap=cmap, norm=plt.Normalize(vmin=w_min, vmax=w_max)
            )
            cbar_a = fig.colorbar(
                sm, ax=ax_a, orientation="horizontal", pad=0.06, shrink=0.7
            )
            cbar_a.set_label(f"PC {pc_idx + 1} Weight", fontsize=9)

            # --- PANEL (b): Eigenvalue Scree Plot ---
            components_x = np.arange(1, len(eigenvalues) + 1)
            ax_b.plot(
                components_x,
                eigenvalues,
                "o-",
                color="black",
                markersize=4,
                linewidth=1,
                mfc="white",
            )

            # Highlight current PC
            ax_b.plot(
                pc_idx + 1,
                eigenvalues[pc_idx],
                "s",
                color="crimson",
                markersize=7,
                label=f"Active PC {pc_idx + 1}",
            )

            # Draw Marchenko-Pastur lambda_max threshold
            ax_b.axhline(
                lambda_max,
                color="gray",
                linestyle="--",
                linewidth=1,
                label=r"$\lambda_{max}$ (Noise Threshold)" + f" = {lambda_max:.2f}",
            )

            ax_b.set_xlabel("PC Number", fontsize=9)
            ax_b.set_ylabel("Eigenvalue", fontsize=9)
            ax_b.set_title("b  Eigenvalue Spectrum", fontweight="bold", loc="left")
            ax_b.legend(frameon=False, fontsize=8, loc="upper right")
            sns.despine(ax=ax_b)

            # --- PANEL (c): Trial-by-Trial PC Score Heatmap ---
            vmax = np.percentile(np.abs(trial_scores), 98)
            im = ax_c.imshow(
                trial_scores,
                aspect="auto",
                extent=[
                    peth_window[0],
                    peth_window[1],
                    len(events_start),
                    1,
                ],
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                origin="upper",
            )

            ax_c.axvline(0, color="black", linestyle="--", linewidth=1.2)
            ax_c.set_xlabel(
                f"Time from {event_type.capitalize()} Onset (s)", fontsize=10
            )
            ax_c.set_ylabel("Trial Number", fontsize=10)
            ax_c.set_title(
                f"c  Trial-by-Trial PC {pc_idx + 1} Score",
                fontweight="bold",
                loc="left",
            )

            cbar_c = fig.colorbar(im, ax=ax_c, pad=0.02)
            cbar_c.set_label("PC Score", fontsize=9)
            sns.despine(ax=ax_c)

            fig.suptitle(
                f"Component {pc_idx + 1} Dynamics - Session: {session_key}",
                fontsize=13,
                fontweight="bold",
                y=0.98,
            )
            if save_path is not None:
                os.makedirs(save_path, exist_ok=True)
                name_path = os.path.join(
                    save_path,
                    f"component_event_figure_{session_key}_PC{pc_idx + 1}_{event_type}_{epoch}_{winMS}_{match_winMS}ms.png",
                )
                fig.savefig(name_path)

            plt.show()

    def plot_spike_raster(
        self, spike_group, eigenvectors, cell_ids, template_idx=0, time_window=None
    ):
        """Plots a traditional tick raster sorted by PC weight."""
        # 1. Sort neurons by PC template weight (highest weights at the top)
        weights = eigenvectors[:, template_idx]
        sorted_indices = np.argsort(weights)  # Ascending order for display

        fig, ax = plt.subplots(figsize=(12, 6))

        # 2. Iterate through sorted cells and plot spike ticks
        for y_pos, cell_idx in enumerate(sorted_indices):
            cell_id = cell_ids[cell_idx]
            spikes = spike_group[cell_id].times("s")

            if time_window is not None:
                spikes = spikes[(spikes >= time_window[0]) & (spikes <= time_window[1])]

            # Draw vertical ticks for each spike
            ax.vlines(
                spikes,
                y_pos - 0.4,
                y_pos + 0.4,
                color="black",
                linewidth=0.7,
                alpha=0.8,
            )

        ax.set_ylim(-0.5, len(cell_ids) - 0.5)
        ax.set_ylabel("Cells (Sorted by PC Weight)", fontsize=11)
        ax.set_xlabel("Time (s)", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if time_window:
            ax.set_xlim(time_window)

        plt.tight_layout()
        plt.show()

    def plot_q_tsd_heatmap(
        self,
        neuron_session_data,
        session_key,
        template_idx=0,
        sigma_bins=1,
        time_window=None,
        vmax_percentile=98,
    ):
        """Plots a population activity heatmap directly from q_tsd."""
        from neuroencoders.utils.viz_params import EPOCHS_PALETTE

        data = neuron_session_data[session_key]
        q_tsd: Tsd = data.get("q_tsd", None)

        if q_tsd is None:
            mouse_name, group_label = split_mouse_manipe(session_key)
            results = (
                self.results_df.xs(
                    (mouse_name, group_label), level=("mouse_name", "manipe")
                )
                .iloc[0]
                .results
            )
            q_tsd = TsGroup(
                {
                    id: results.DataHelper.get_spike_data()[id]
                    for num, id in enumerate(data["cell_ids"])
                }
            ).count(data["match_winMS"] / 1000)
        eigenvectors = data.get("eigenvectors", None)
        epochs = data["epochs"]

        if time_window is not None:
            t_start, t_end = time_window

        if eigenvectors is None:
            print(
                f"No eigenvectors found for session '{session_key}'. Cannot sort cells."
            )
            return
        if time_window is not None:
            q_tsd = q_tsd.get(time_window[0], time_window[1])

        time_sec = q_tsd.times("s")
        dt = np.median(np.diff(time_sec))

        # Convert counts to Firing Rate (Hz): Shape (Time, Cells) -> Transpose to (Cells, Time)
        fr_matrix = (q_tsd.values / dt).T

        # Optional Gaussian smoothing along the time axis
        if sigma_bins > 0:
            fr_matrix = gaussian_filter1d(fr_matrix, sigma=sigma_bins, axis=1)

        # Sort cells by PC weight
        if eigenvectors is not None:
            weights = eigenvectors[:, template_idx]
            sorted_indices = np.argsort(weights)
            fr_matrix = fr_matrix[sorted_indices, :]

        fig, ax = plt.subplots(figsize=(12, 5))

        # Clip extreme values so high-firing outliers don't wash out the colormap
        vmax = np.percentile(fr_matrix, vmax_percentile)

        im = ax.imshow(
            fr_matrix,
            aspect="auto",
            origin="lower",
            cmap="Greys",  # 'Greys', 'viridis', or 'magma' work best
            extent=[time_sec[0], time_sec[-1], 0, fr_matrix.shape[0]],
            vmax=vmax,
            vmin=0,
            interpolation="nearest",
        )

        cbar = plt.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("Firing Rate (Hz)", fontsize=10)

        ax.set_ylabel("Cells (Sorted by PC Weight)", fontsize=11)
        ax.set_xlabel("Time (s)", fontsize=11)

        to_legend = {}
        for epoch_name, interval in epochs.items():
            if len(interval) > 0:
                for start, stop in zip(interval.start, interval.end):
                    if time_window is not None and (stop < t_start or start > t_end):
                        continue
                    color = EPOCHS_PALETTE.get(epoch_name, None)
                    if color is None:
                        continue
                    start = max(start, t_start) if time_window is not None else start
                    stop = min(stop, t_end) if time_window is not None else stop
                    ax.axvspan(
                        start,
                        stop,
                        color=color,
                        alpha=0.15 if "sleep" in epoch_name else 0.1,
                    )
                    to_legend[epoch_name] = color

        for k, v in to_legend.items():
            ax.plot([], [], color=v, alpha=0.3, label=k.upper(), linewidth=6)

        ax.legend(frameon=True, fontsize=8, loc="upper right")

        plt.tight_layout()
        plt.show()

    def compute_reactivation(self, **kwargs) -> Dict[str, Any]:
        pipeline = AssemblyReactivationPipeline()
        return pipeline.compute_assembly_reactivation(
            results_df=kwargs.pop("results_df", self.results_df), **kwargs
        )

    def compute_latent_reactivation(self, **kwargs) -> Dict[str, Any]:
        pipeline = AssemblyReactivationPipeline()
        return pipeline.compute_latent_assembly_reactivation(
            results_df=self.results_df, **kwargs
        )

    def plot_cohort_reactivation_summary(
        self,
        all_session_data: Dict[str, Any],
        template_idx: int = 0,
        save_fig_path: Optional[str] = None,
        show: bool = True,
    ):
        """Plot cohort-level pooled reactivation dynamics across sleep states and epochs.

        Generates a 4-panel dashboard:
        - Panel A: Pooled Reactivation Strength across Wake, NREM, and REM.
        - Panel B: Pre-Sleep SWS vs. Post-Sleep SWS Consolidation (Paired Scatter + Stats).
        - Panel C: Pre vs. Post SWS Change Bar Plot with Session Overlay.
        - Panel D: Timeline across Macro Epochs (Hab, Pre-Sleep, Cond, Post-Sleep).

        Parameters
        ----------
        all_session_data : dict
            The output dictionary returned by loader.compute_reactivation().
        template_idx : int, default=0
            Which assembly template index to pool across sessions.
        save_fig_path : str, optional
            Path to export the pooled summary figure.
        show : bool, default=True
            Whether to display the figure interactively.
        """
        import os

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from scipy import stats

        # Filter valid session keys
        session_keys = [
            k
            for k in all_session_data.keys()
            if k not in {"winMS", "match_winMS", "template", "method"}
            and isinstance(all_session_data[k], dict)
        ]
        if not session_keys:
            print("No valid session data found in all_session_data.")
            return

        rows = []
        for s_key in session_keys:
            if len(s_key.split("_")) < 2:
                print(f"Skipping session key {s_key} due to unexpected format.")
                continue
            mouse_name, group_label = _parse_session_key(s_key)
            if (
                mouse_name is None
                or group_label is None
                or mouse_name
                not in self.results_df.index.get_level_values("mouse_name")
            ):
                print(f"Skipping session key {s_key} due to parsing issues.")
                continue
            s_data = all_session_data[s_key]
            summaries = s_data.get("summaries", {})

            # Extract summary dict for the requested template index
            t_summary = summaries.get(template_idx, {})
            if not t_summary:
                continue

            rows.append(
                {
                    "session": s_key,
                    "pre_test": t_summary.get("pre_test", np.nan),
                    "pre_sleep": t_summary.get("pre_sleep", np.nan),
                    "pre_sleep_sws": t_summary.get("pre_sleep_sws", np.nan),
                    "pre_sleep_rem": t_summary.get("pre_sleep_rem", np.nan),
                    "hab": t_summary.get("hab", np.nan),
                    "cond": t_summary.get("cond", np.nan),
                    "cond_ripples": t_summary.get("cond_ripples", np.nan),
                    "cond_freeze": t_summary.get("cond_freeze", np.nan),
                    "post_test": t_summary.get("post_test", np.nan),
                    "post_sleep": t_summary.get("post_sleep", np.nan),
                    "post_sleep_sws": t_summary.get("post_sleep_sws", np.nan),
                    "post_sleep_rem": t_summary.get("post_sleep_rem", np.nan),
                }
            )

        df_cohort = pd.DataFrame(rows)
        if df_cohort.empty:
            print(f"No summary data found for template index #{template_idx}.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        # ----------------------------------------------------------------------
        # PANEL A: Reactivation by Primary Sleep State (Wake vs. NREM vs. REM)
        # ----------------------------------------------------------------------
        ax_a = axes[0, 0]
        wake_vals = df_cohort["cond"].dropna().to_numpy()
        nrem_vals = df_cohort["post_sleep_sws"].dropna().to_numpy()
        rem_vals = df_cohort["post_sleep_rem"].dropna().to_numpy()

        state_data = [wake_vals, nrem_vals, rem_vals]
        state_labels = ["Wake (Cond)", "NREM (SWS)", "REM"]
        colors_a = ["#7F7F7F", "#2C7FB8", "#D7191C"]

        means_a = [np.nanmean(v) if len(v) > 0 else np.nan for v in state_data]
        sems_a = [
            stats.sem(v, nan_policy="omit") if len(v) > 1 else 0.0 for v in state_data
        ]

        pos_a = np.arange(len(state_labels))
        ax_a.bar(
            pos_a,
            means_a,
            yerr=sems_a,
            color=colors_a,
            alpha=0.75,
            edgecolor="black",
            capsize=4,
        )

        # Scatter session dots with jitter
        for i, vals in enumerate(state_data):
            if len(vals) > 0:
                jitter = np.random.uniform(-0.08, 0.08, size=len(vals))
                ax_a.scatter(
                    np.full_like(vals, pos_a[i]) + jitter,
                    vals,
                    color="black",
                    alpha=0.6,
                    s=20,
                )

        ax_a.set_xticks(pos_a)
        ax_a.set_xticklabels(state_labels)
        ax_a.set_ylabel("Reactivation Strength (A.U.)")
        ax_a.set_title("A. Cohort Reactivation by State")
        sns.despine(ax=ax_a)

        # ----------------------------------------------------------------------
        # PANEL B: Pre-Sleep SWS vs Post-Sleep SWS (Paired Scatter + Stats)
        # ----------------------------------------------------------------------
        ax_b = axes[0, 1]
        valid_sws = df_cohort[["pre_sleep_sws", "post_sleep_sws"]].dropna()

        if len(valid_sws) >= 2:
            pre_sws = valid_sws["pre_sleep_sws"].to_numpy()
            post_sws = valid_sws["post_sleep_sws"].to_numpy()

            ax_b.scatter(
                pre_sws, post_sws, color="#2C7FB8", s=40, edgecolors="black", alpha=0.8
            )

            # 1:1 Identity Line
            min_val = min(np.min(pre_sws), np.min(post_sws))
            max_val = max(np.max(pre_sws), np.max(post_sws))
            ax_b.plot(
                [min_val, max_val],
                [min_val, max_val],
                "k--",
                alpha=0.6,
                label="Identity (1:1)",
            )

            # Paired Wilcoxon / t-test
            try:
                stat_val, p_val = stats.wilcoxon(pre_sws, post_sws)
                stat_name = "Wilcoxon"
            except Exception:
                stat_val, p_val = stats.ttest_rel(pre_sws, post_sws)
                stat_name = "t-test"

            r_val, _ = (
                stats.pearsonr(pre_sws, post_sws)
                if len(pre_sws) > 2
                else (np.nan, np.nan)
            )

            ax_b.set_title(
                f"B. SWS Consolidation ({stat_name} p={p_val:.3f}, r={r_val:.2f})"
            )
            ax_b.set_xlabel("Pre-Sleep SWS Reactivation")
            ax_b.set_ylabel("Post-Sleep SWS Reactivation")
            ax_b.legend(frameon=False, fontsize=8)
        else:
            ax_b.text(
                0.5, 0.5, "Insufficient SWS Paired Samples", ha="center", va="center"
            )
            ax_b.set_title("B. SWS Consolidation (Pre vs Post)")

        sns.despine(ax=ax_b)

        # ----------------------------------------------------------------------
        # PANEL C: Pre vs. Post Sleep SWS Paired Line Changes
        # ----------------------------------------------------------------------
        ax_c = axes[1, 0]
        if len(valid_sws) >= 2:
            for _, row in valid_sws.iterrows():
                y_pre = row["pre_sleep_sws"]
                y_post = row["post_sleep_sws"]
                color = "#D7191C" if y_post > y_pre else "#7F7F7F"
                ax_c.plot(
                    [0, 1], [y_pre, y_post], "o-", color=color, alpha=0.6, linewidth=1.5
                )

            ax_c.set_xticks([0, 1])
            ax_c.set_xticklabels(["Pre-Sleep SWS", "Post-Sleep SWS"])
            ax_c.set_ylabel("Reactivation Score")
            ax_c.set_title("C. Individual Session Trajectories (Pre -> Post)")
        else:
            ax_c.text(0.5, 0.5, "Insufficient SWS Data", ha="center", va="center")

        sns.despine(ax=ax_c)

        # ----------------------------------------------------------------------
        # PANEL D: Full Epoch Timeline (Hab -> PreSleep -> Cond -> PostSleep)
        # ----------------------------------------------------------------------
        ax_d = axes[1, 1]
        epoch_cols = ["hab", "pre_sleep_sws", "cond", "post_sleep_sws"]
        epoch_disp = ["Hab", "Pre-Sleep SWS", "Cond", "Post-Sleep SWS"]
        epoch_colors = ["#CCCCCC", "#CAE62F", "#E60000", "#333333"]

        means_d = [df_cohort[col].mean(skipna=True) for col in epoch_cols]
        sems_d = [
            stats.sem(df_cohort[col].dropna())
            if len(df_cohort[col].dropna()) > 1
            else 0.0
            for col in epoch_cols
        ]

        pos_d = np.arange(len(epoch_disp))
        ax_d.bar(
            pos_d,
            means_d,
            yerr=sems_d,
            color=epoch_colors,
            edgecolor="black",
            alpha=0.8,
            capsize=4,
        )

        ax_d.set_xticks(pos_d)
        ax_d.set_xticklabels(epoch_disp, rotation=15)
        ax_d.set_ylabel("Reactivation Score")
        ax_d.set_title(f"D. Timeline Across Epochs (Template #{template_idx + 1})")
        sns.despine(ax=ax_d)

        plt.tight_layout()

        if save_fig_path:
            os.makedirs(save_fig_path, exist_ok=True)
            fig.savefig(
                f"{save_fig_path}/cohort_reactivation_summary_pattern_{template_idx + 1}.png",
                dpi=300,
                bbox_inches="tight",
            )

        if show:
            plt.show()
        else:
            plt.close(fig)

    def plot_spatial_zone_behavior_correlation(
        self,
        dict_list,
        dict_names,
        results_df=None,
        zone="Shock",
        select_pre="pre_sleep",
        select_pre_sub=None,
        select_post="post_sleep",
        select_post_sub=None,
        rs_metric="rate",
        threshold_sd=DEFAULT_THRESHOLD_SD,
        threshold_val=None,
        min_members=3,
        force_members=None,
        map_type="rs_peaks",  # or "weights" or "rs_continuous"
        map_epoch="mov",
        n_bins_2d=20,
        save_dir: Optional[str] = None,
        zone_def=ZONEDEF,
        zone_labels=ZONELABELS,
        zone_colors=ZONE_COLORS,
    ):
        """
        Computes 2D spatial assembly maps, splits them into geometric maze zones,
        and plots the correlation between zone-specific assembly activity and
        behavioral metrics (Delta Latency & Delta Occupancy).
        """

        if results_df is None:
            results_df = self.results_df

        group_colors = {
            "PAG": "red",
            "MFB": "green",
            "Reversal": "xkcd:purple",
            "WeirdPAG": "orange",
            "WeirdMFB": "cyan",
            "Known": "grey",
        }

        def get_sub_intervals(sub_name, results):
            components = [comp.strip() for comp in sub_name.lower().split("+")]
            combined = None
            for comp in components:
                if "ripple" in comp:
                    current = results.DataHelper.get_ripples_epochs(
                        before=0.07, after=0.07
                    )
                elif "freez" in comp:
                    current = results.DataHelper.get_freeze_epochs()
                elif "mov" in comp:
                    current = results.DataHelper.get_mov_epochs()
                elif "sws" in comp or "nrem" in comp:
                    current = results.DataHelper.get_sws_epochs(
                        network_path=results.network_path
                    )
                elif "rem" in comp:
                    current = results.DataHelper.get_rem_epochs(
                        network_path=results.network_path
                    )
                elif "stim" in comp:
                    current = results.DataHelper.get_stim_epochs()
                else:
                    raise ValueError(f"Unknown sub-state component: {comp}")

                if combined is None:
                    combined = current
                else:
                    combined = combined.intersect(current)
            return combined

        # ---------------------------------------------------------------------
        # 1. DATA EXTRACTION & SPATIAL ZONE MAPPING
        # ---------------------------------------------------------------------
        df_data = []

        for d_idx, dict_name in enumerate(dict_names):
            r_dict = dict_list[d_idx]

            for (mouse_name, manipe), df in results_df.groupby(
                by=["mouse_name", "manipe"]
            ):
                session_id = f"{mouse_name}_{manipe}"
                if session_id not in r_dict:
                    continue

                results = df.iloc[0].results
                data = r_dict[session_id]
                epochs = data["epochs"]
                rs_templates = data["rs"]

                # Extract Behavior
                try:
                    lat_pre = results.DataHelper.get_first_entry_latency(
                        session_type="TestPre", zone=zone, max_duration=600
                    )
                    lat_post = results.DataHelper.get_first_entry_latency(
                        session_type="TestPost", zone=zone, max_duration=600
                    )
                    occ_pre = results.DataHelper.get_zone_occupancy(
                        session_type="TestPre", zone=zone
                    )
                    occ_post = results.DataHelper.get_zone_occupancy(
                        session_type="TestPost", zone=zone
                    )
                    delta_lat = lat_post - lat_pre
                    delta_occ = (
                        (occ_post - occ_pre) / occ_pre if occ_pre > 0 else np.nan
                    )
                except Exception:
                    print(
                        f"Warning: Could not compute latency/occupancy for {session_id}. Skipping."
                    )
                    continue

                ep_sel_pre = epochs.get(select_pre)
                ep_sel_post = epochs.get(select_post)
                if not ep_sel_pre or not ep_sel_post:
                    continue

                try:
                    if select_pre_sub:
                        ep_sel_pre = ep_sel_pre.intersect(
                            get_sub_intervals(select_pre_sub, results)
                        )
                    if select_post_sub:
                        ep_sel_post = ep_sel_post.intersect(
                            get_sub_intervals(select_post_sub, results)
                        )
                except Exception:
                    continue

                # Identify Best PC
                all_weights = data["eigenvectors"]
                best_pc, best_delta_rs, best_w = None, -np.inf, None

                for t_idx, rs_tsd in rs_templates.items():
                    w = all_weights[:, t_idx].copy()
                    if np.abs(np.min(w)) > np.max(w):
                        w = -w

                    th_w = 1.0 / np.sqrt(max(len(w), 1))
                    if np.sum(w > th_w) < min_members:
                        if force_members:
                            sorted_w = np.sort(w)
                            th_w = (
                                sorted_w[-force_members]
                                if isinstance(force_members, int)
                                else sorted_w[-min_members]
                            )
                        else:
                            continue

                    metric_pre = compute_rs_feature(
                        rs_tsd,
                        ep_sel_pre,
                        rs_metric,
                        threshold_val=threshold_val,
                        threshold_sd=threshold_sd,
                        baseline_tsd=rs_tsd.restrict(ep_sel_pre),
                    )
                    metric_post = compute_rs_feature(
                        rs_tsd,
                        ep_sel_post,
                        rs_metric,
                        threshold_val=threshold_val,
                        threshold_sd=threshold_sd,
                        baseline_tsd=rs_tsd.restrict(ep_sel_pre),
                    )

                    if pd.isna(metric_pre) or pd.isna(metric_post):
                        continue

                    delta_rs = metric_post - metric_pre
                    if delta_rs > best_delta_rs:
                        best_delta_rs = delta_rs
                        best_pc, best_w = t_idx, w

                if best_pc is None:
                    continue

                best_rs_tsd = rs_templates[best_pc]
                base_tsd_for_th = best_rs_tsd.restrict(
                    epochs.get("pre_sleep", ep_sel_pre)
                )
                benchenane_th = np.nanmean(
                    base_tsd_for_th.values
                ) + threshold_sd * np.nanstd(base_tsd_for_th.values)

                # Compute Spatial 2D Map Epoch
                hab_pre_ep = (
                    results.hab.union(results.full_pre)
                    .union(results.pre)
                    .union(results.cond)
                )
                if map_epoch == "mov":
                    mov_epochs = results.DataHelper.get_mov_epochs()

                    target_ep = hab_pre_ep.intersect(mov_epochs)

                elif map_epoch == "all_no_ripples":
                    target_ep = hab_pre_ep.set_diff(
                        results.DataHelper.get_ripples_epochs(before=0.1, after=0.1)
                    ).set_diff(results.DataHelper.get_freeze_epochs())
                else:
                    target_ep = hab_pre_ep

                pos_tsd = TsdFrame(
                    t=results.DataHelper.fullBehavior["positionTime"].flatten(),
                    d=results.DataHelper.fullBehavior["Positions"][:, :2],
                    columns=["x", "y"],
                )

                assembly_rate_map = None

                # Generate 2D Map (Transposed so X is horizontal, Y is vertical)
                if map_type == "rs_peaks":
                    rs_target = best_rs_tsd.restrict(target_ep)
                    if len(rs_target) > 0:
                        dt = np.median(np.diff(rs_target.times()))
                        peak_idxs, _ = find_peaks(
                            rs_target.values,
                            height=benchenane_th,
                            distance=max(1, int(0.1 / dt)),
                        )
                        if len(peak_idxs) > 5:
                            rs_events = TsGroup({0: Ts(t=rs_target.times()[peak_idxs])})
                            tc_2d = compute_tuning_curves(
                                data=rs_events,
                                features=pos_tsd,
                                epochs=target_ep,
                                bins=n_bins_2d,
                                range=[(0, 1), (0, 1)],
                            )
                            assembly_rate_map = gaussian_filter_nan(
                                tc_2d.values, sigma=(0, 1, 1)
                            )[0].T

                elif map_type == "rs_continuous":
                    rs_target = best_rs_tsd.restrict(target_ep)
                    if len(rs_target) > 0:
                        tc_2d = compute_tuning_curves(
                            data=rs_target,
                            features=pos_tsd,
                            epochs=target_ep,
                            bins=n_bins_2d,
                            range=[(0, 1), (0, 1)],
                        )
                        tc_arr = (
                            tc_2d.values[0]
                            if hasattr(tc_2d, "values")
                            else np.array(tc_2d)
                        )
                        assembly_rate_map = gaussian_filter_nan(tc_arr, sigma=(1, 1)).T

                elif map_type == "weights":
                    members_idx = np.where(best_w > th_w)[0]
                    if len(members_idx) > 0:
                        q_tsd = TsGroup(
                            {
                                id: results.DataHelper.get_spike_data()[id]
                                for num, id in enumerate(data["cell_ids"])
                            }
                        ).count(0.01)
                        tsgroup_core = TsGroup(
                            {
                                m_i: Ts(t=q_tsd.index[q_tsd.values[:, m_i] > 0])
                                for m_i in members_idx
                            }
                        )
                        if len(tsgroup_core) > 0:
                            tc_2d = compute_tuning_curves(
                                data=tsgroup_core,
                                features=pos_tsd,
                                epochs=target_ep,
                                bins=n_bins_2d,
                                range=[(0, 1), (0, 1)],
                            )
                            tc_filtered = gaussian_filter_nan(
                                tc_2d.values, sigma=(0, 1, 1)
                            )

                            assembly_rate_map = np.zeros((n_bins_2d, n_bins_2d))
                            w_sum = 0.0
                            for i, u in enumerate(tc_2d.unit.to_numpy()):
                                assembly_rate_map += best_w[u] * tc_filtered[i].T
                                w_sum += best_w[u]
                            if w_sum > 0:
                                assembly_rate_map /= w_sum
                else:
                    raise ValueError(
                        f"Unknonw map_type {map_type}. Was expecting one of 'rs_peaks', 'weights', 'rs_continuous'."
                    )

                if assembly_rate_map is not None:
                    # Apply Mask
                    mask = ~results.get_allowed_mask_for_bin_size(
                        n_bins_2d, n_bins_2d
                    ).T
                    assembly_rate_map[mask] = np.nan
                    max_rate = np.nanmax(assembly_rate_map)
                    if max_rate > 0:
                        assembly_rate_map /= max_rate

                    # EXTRACT ZONE ACTIVITIES
                    row_data = {
                        "Mouse": mouse_name,
                        "Group": manipe,
                        "DictName": dict_name,
                        "Delta_Latency": delta_lat,
                        "Delta_Occupancy": delta_occ,
                    }

                    # Create geometric meshgrid aligned with the map
                    x_centers = np.linspace(0, 1, n_bins_2d)
                    y_centers = np.linspace(0, 1, n_bins_2d)
                    X_grid, Y_grid = np.meshgrid(x_centers, y_centers)

                    for z_idx, z_label in enumerate(zone_labels):
                        x_b, y_b = zone_def[z_idx]
                        z_mask = (
                            (X_grid >= x_b[0])
                            & (X_grid <= x_b[1])
                            & (Y_grid >= y_b[0])
                            & (Y_grid <= y_b[1])
                        )
                        z_vals = assembly_rate_map[z_mask]
                        # np.nanmean naturally ignores the maze mask NaNs inside the geometric bounds!
                        row_data[z_label] = (
                            np.nanmean(z_vals) if np.any(~np.isnan(z_vals)) else 0.0
                        )

                    df_data.append(row_data)

        # ---------------------------------------------------------------------
        # 2. PLOTTING CORRELATIONS
        # ---------------------------------------------------------------------
        df = pd.DataFrame(df_data)
        if df.empty:
            print("No valid spatial maps / behaviors found.")
            return

        for group in df["Group"].unique():
            if group not in group_colors:
                group_colors[group] = "gray"

        n_zones = len(zone_labels)
        for dict_name in dict_names:
            df_plot = df[df["DictName"] == dict_name]
            if df_plot.empty:
                continue

            fig, axes = plt.subplots(
                2, n_zones, figsize=(4 * n_zones, 10), constrained_layout=True
            )
            metrics = [
                ("Delta_Latency", r"$\Delta$ Latency (s)"),
                ("Delta_Occupancy", r"$\Delta$ Occupancy (%)"),
            ]

            for row_idx, (y_var, y_label) in enumerate(metrics):
                for col_idx, z_label in enumerate(zone_labels):
                    ax = axes[row_idx, col_idx]

                    sns.scatterplot(
                        data=df_plot,
                        x=z_label,
                        y=y_var,
                        hue="Group",
                        s=120,
                        alpha=0.8,
                        palette=group_colors,
                        edgecolor="black",
                        legend=False,
                        ax=ax,
                    )

                    leg_patches = []
                    for group in df_plot["Group"].unique():
                        g_df = df_plot[df_plot["Group"] == group].dropna(
                            subset=[z_label, y_var]
                        )
                        if len(g_df) >= 3:
                            rho, pval = spearmanr(g_df[z_label], g_df[y_var])
                            c = group_colors[group]
                            sns.regplot(
                                data=g_df,
                                x=z_label,
                                y=y_var,
                                scatter=False,
                                color=c,
                                line_kws={"linestyle": "-", "alpha": 0.8},
                                ax=ax,
                            )
                            leg_patches.append(
                                Patch(
                                    color=c,
                                    label=rf"{group} ($\rho$={rho:.2f}, p={pval:.2f})",
                                )
                            )

                    if leg_patches:
                        ax.legend(handles=leg_patches, loc="best", fontsize=9)

                    ax.set_title(
                        f"{z_label} Zone", fontweight="bold", color=zone_colors[z_label]
                    )
                    ax.set_xlabel(f"Norm. Activity in {z_label}")
                    ax.set_ylabel(y_label if col_idx == 0 else "")

            fig.suptitle(
                f"[{dict_name}] Correlation of Regional Assembly Activity vs Behavior\n"
                f"Map Type: {map_type} | Epoch: {map_epoch}",
                fontweight="bold",
                fontsize=16,
            )
            sns.despine()

            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                file_name = (
                    f"zone_corr_{dict_name}_{rs_metric}_{map_type}_{map_epoch}.png"
                )
                fig.savefig(os.path.join(save_dir, file_name))

            plt.show()

    def plot_empirical_consolidation_dynamics(
        self,
        dict_list,
        dict_names,
        results_df=None,
        zone="Shock",
        select_pre="pre_sleep",
        select_pre_sub=None,
        select_post="post_sleep",
        select_post_sub=None,
        awake_phase="cond",
        awake_sub="ripples",
        sleep_phase="post_sleep",
        sleep_sub="sws",
        rs_metric="rate",
        threshold_sd=DEFAULT_THRESHOLD_SD,
        threshold_val=None,
        example_mouse=None,
        min_members=3,
        force_members=None,
        plot_individual_maps=True,
        map_type="rs_peaks",  # or "weights" or "rs_continuous"
        map_epoch="mov",
        save_dir: Optional[str] = None,
    ):
        """
        Evaluates consolidation dynamics (Sleep vs. Awake RS), displays shared-scale
        hypnogram RS traces, maps physical 2D place fields of core assembly members,
        and details single-cell mechanisms using native Pynapple functions.
        """
        if results_df is None:
            results_df = getattr(self, "results_df", None)
            if results_df is None:
                raise ValueError(
                    "results_df must be provided or exist inside the loader object."
                )

        n_dicts = len(dict_list)
        n_rows = 1 + n_dicts * 2
        n_cols = 5
        fig = plt.figure(figsize=(34, 6 * n_rows), constrained_layout=True)
        gs = fig.add_gridspec(n_rows, n_cols)

        group_colors = {
            "PAG": "red",
            "MFB": "green",
            "Reversal": "xkcd:purple",
            "WeirdPAG": "orange",
            "WeirdMFB": "cyan",
            "Known": "grey",
        }

        str_awake = (
            f"{awake_phase.title()} {awake_sub.title() if awake_sub else ''}".strip()
        )
        str_sleep = (
            f"{sleep_phase.title()} {sleep_sub.title() if sleep_sub else ''}".strip()
        )

        pf_dict = {
            "weights": "Weighted Assembly Place Field",
            "rs_peaks": "Subnetwork activation rate",
            "rs_continuous": "RS Tuning Curve",
        }

        def get_sub_intervals(sub_name, results):
            components = [comp.strip() for comp in sub_name.lower().split("+")]
            combined = None
            for comp in components:
                if "ripple" in comp:
                    current = results.DataHelper.get_ripples_epochs(
                        before=0.07, after=0.07
                    )
                elif "freez" in comp:
                    current = results.DataHelper.get_freeze_epochs()
                elif "mov" in comp:
                    current = results.DataHelper.get_mov_epochs()
                elif "sws" in comp or "nrem" in comp:
                    current = results.DataHelper.get_sws_epochs(
                        network_path=results.network_path
                    )
                elif "rem" in comp:
                    current = results.DataHelper.get_rem_epochs(
                        network_path=results.network_path
                    )
                elif "stim" in comp:
                    current = results.DataHelper.get_stim_epochs()
                elif "wake" in comp:
                    if "sleep" in comp:
                        current = results.DataHelper.get_sleep_wake_epochs(
                            network_path=results.network_path
                        )
                    elif "micro" in comp:
                        current = results.DataHelper.get_micro_wake_epochs(
                            network_path=results.network_path
                        )
                    else:
                        pos_time = results.DataHelper.fullBehavior["positionTime"]
                        full_epoch = IntervalSet(
                            start=[float(np.nanmin(pos_time))],
                            end=[float(np.nanmax(pos_time))],
                        )
                        sleep_array = results.DataHelper.fullBehavior["Times"][
                            "sleepEpochs"
                        ].reshape(-1, 2)
                        sort_idx = np.argsort(sleep_array[:, 0])
                        sleep_epoch = IntervalSet(
                            start=sleep_array[:, 0][sort_idx],
                            end=sleep_array[:, 1][sort_idx],
                        )
                        current = full_epoch.set_diff(sleep_epoch)
                else:
                    raise ValueError(f"Unknown sub-state component: {comp}")

                if combined is None:
                    combined = current
                else:
                    combined = combined.intersect(current)
            return combined

        example_plotted = False
        full_spatial_maps_by_group = []

        for d_idx, dict_name in enumerate(dict_names):
            r_dict = dict_list[d_idx]
            scatter_data = []

            spatial_maps_by_group = {
                "PAG": {"maps": [], "mice": []},
                "MFB": {"maps": [], "mice": []},
            }
            global_extent = [0, 1, 0, 1]
            n_bins_2d = 20

            for (mouse_name, manipe), df in results_df.groupby(
                by=["mouse_name", "manipe"]
            ):
                session_id = f"{mouse_name}_{manipe}"
                if session_id not in r_dict:
                    continue

                results: Mouse_Results = df.iloc[0].results
                data = r_dict[session_id]
                epochs = data["epochs"]
                rs_templates = data["rs"]

                try:
                    lat_pre = results.DataHelper.get_first_entry_latency(
                        session_type="TestPre", zone=zone, max_duration=600
                    )
                    lat_post = results.DataHelper.get_first_entry_latency(
                        session_type="TestPost", zone=zone, max_duration=600
                    )
                    occ_pre = results.DataHelper.get_zone_occupancy(
                        session_type="TestPre", zone=zone
                    )
                    occ_post = results.DataHelper.get_zone_occupancy(
                        session_type="TestPost", zone=zone
                    )
                    delta_lat = lat_post - lat_pre
                    delta_occ = (
                        (occ_post - occ_pre) / occ_pre if occ_pre > 0 else np.nan
                    )
                except Exception as e:
                    print(
                        f"Warning: Could not compute latency/occupancy for {session_id} because of {e}. Skipping."
                    )
                    continue

                ep_sel_pre = epochs.get(select_pre)
                ep_sel_post = epochs.get(select_post)
                ep_awake = epochs.get(awake_phase)
                ep_sleep = epochs.get(sleep_phase)

                if not ep_sel_pre or not ep_sel_post or not ep_awake or not ep_sleep:
                    continue

                try:
                    if select_pre_sub:
                        ep_sel_pre = ep_sel_pre.intersect(
                            get_sub_intervals(select_pre_sub, results)
                        )
                    if select_post_sub:
                        ep_sel_post = ep_sel_post.intersect(
                            get_sub_intervals(select_post_sub, results)
                        )
                    if awake_sub:
                        ep_awake = ep_awake.intersect(
                            get_sub_intervals(awake_sub, results)
                        )
                    if sleep_sub:
                        ep_sleep = ep_sleep.intersect(
                            get_sub_intervals(sleep_sub, results)
                        )
                except Exception:
                    print(
                        f"Warning: Could not compute sub-intervals for {session_id}. Skipping."
                    )
                    continue

                all_weights = data["eigenvectors"]
                best_pc = None
                best_delta_rs = -np.inf
                best_w = None

                for t_idx, rs_tsd in rs_templates.items():
                    w = all_weights[:, t_idx].copy()
                    if np.abs(np.min(w)) > np.max(w):
                        w = -w

                    n_cells = len(w)
                    th_w = 1.0 / np.sqrt(max(n_cells, 1))

                    if np.sum(w > th_w) < min_members:
                        if force_members is not None and force_members > 0:
                            sorted_w = np.sort(w)
                            if isinstance(force_members, bool) and force_members:
                                th_w = (
                                    sorted_w[-min_members]
                                    if min_members < len(w)
                                    else np.min(w)
                                )
                            elif isinstance(force_members, int):
                                if force_members < len(sorted_w):
                                    th_w = sorted_w[-force_members]
                        else:
                            if np.sum(w > th_w) < 3:
                                continue
                            warn(
                                f"Warning: Session {session_id}, PC {t_idx} has fewer than {min_members} members above threshold. Adjusting min_members to {np.sum(w > th_w)}."
                            )
                            min_members = np.sum(w > th_w)

                    metric_pre = compute_rs_feature(
                        rs_tsd,
                        ep_sel_pre,
                        rs_metric,
                        threshold_val=threshold_val,
                        threshold_sd=threshold_sd,
                        baseline_tsd=rs_tsd.restrict(ep_sel_pre),
                    )
                    metric_post = compute_rs_feature(
                        rs_tsd,
                        ep_sel_post,
                        rs_metric,
                        threshold_val=threshold_val,
                        threshold_sd=threshold_sd,
                        baseline_tsd=rs_tsd.restrict(ep_sel_pre),
                    )
                    delta_rs = metric_post - metric_pre
                    if delta_rs > best_delta_rs:
                        best_delta_rs = delta_rs
                        best_pc = t_idx
                        best_w = w

                if best_pc is None:
                    continue

                best_rs_tsd = rs_templates[best_pc]
                base_tsd_for_th = best_rs_tsd.restrict(
                    epochs.get("pre_sleep", ep_sel_pre)
                )

                score_awake = compute_rs_feature(
                    best_rs_tsd,
                    ep_awake,
                    rs_metric,
                    threshold_val=threshold_val,
                    threshold_sd=threshold_sd,
                    baseline_tsd=base_tsd_for_th,
                )
                score_sleep = compute_rs_feature(
                    best_rs_tsd,
                    ep_sleep,
                    rs_metric,
                    threshold_val=threshold_val,
                    threshold_sd=threshold_sd,
                    baseline_tsd=base_tsd_for_th,
                )

                scatter_data.append(
                    {
                        "Mouse": mouse_name,
                        "Group": manipe,
                        "Delta_Latency": delta_lat,
                        "Delta_Occupancy": delta_occ,
                        "Score_Awake": score_awake,
                        "Score_Sleep": score_sleep,
                    }
                )

                # ---------------------------------------------------------
                # 2D Place Fields / RS Event Heatmaps
                # ---------------------------------------------------------
                try:
                    hab_pre_ep = results.hab.union(results.full_pre).union(results.pre)
                    if map_epoch == "mov":
                        t = results.DataHelper.fullBehavior["positionTime"].flatten()
                        d = results.DataHelper.fullBehavior["Speed"].flatten()
                        if t.shape[0] == d.shape[0] + 1:
                            t = t[1:]  # Align time and speed arrays if needed
                        speed_tsd = TsdFrame(t=t, d=d)
                        speed_df = speed_tsd.as_dataframe()
                        rolling_median = speed_df.rolling(
                            window=5, center=True, min_periods=1
                        ).median()
                        smoothed_speed = Tsd(
                            rolling_median.index.values,
                            rolling_median.values.flatten(),
                            time_support=speed_tsd.time_support,
                        )
                        mov_epochs = (
                            smoothed_speed.threshold(3, "aboveequal")
                            .time_support.merge_close_intervals(0.2)
                            .drop_short_intervals(1)
                        )

                        target_ep = hab_pre_ep.intersect(mov_epochs)
                    elif map_epoch == "all":
                        target_ep = hab_pre_ep
                    elif map_epoch == "all_no_ripples":
                        target_ep = hab_pre_ep.set_diff(
                            results.DataHelper.get_ripples_epochs(before=0.1, after=0.1)
                        ).set_diff(results.DataHelper.get_freeze_epochs())
                    else:
                        raise ValueError(
                            f"Unknown map_epoch {map_epoch}: can use either 'mov', 'all', or 'all_no_ripples'"
                        )

                    pos_tsd = TsdFrame(
                        t=results.DataHelper.fullBehavior["positionTime"].flatten(),
                        d=results.DataHelper.fullBehavior["Positions"][:, :2],
                        columns=["x", "y"],
                    )

                    assembly_rate_map = None

                    if map_type == "weights":
                        members_idx = np.where(best_w > th_w)[0]
                        if len(members_idx) > 0:
                            q_tsd = TsGroup(
                                {
                                    id: results.DataHelper.get_spike_data()[id]
                                    for id in data["cell_ids"]
                                }
                            ).count(0.01)
                            ts_dict_core = {}
                            for m_i in members_idx:
                                spks_idx = q_tsd.values[:, m_i] > 0
                                ts_dict_core[m_i] = Ts(t=q_tsd.index[spks_idx])

                            if len(ts_dict_core) > 0:
                                tsgroup_core = TsGroup(ts_dict_core)
                                tc_2d = compute_tuning_curves(
                                    data=tsgroup_core,
                                    features=pos_tsd,
                                    epochs=target_ep,
                                    bins=n_bins_2d,
                                    range=[(0, 1), (0, 1)],
                                )
                                tc_2d = tc_2d.copy()
                                tc_2d.values = gaussian_filter_nan(
                                    tc_2d.values, sigma=(0, 1, 1)
                                )
                                tc_2d.values[
                                    :,
                                    ~results.get_allowed_mask_for_bin_size(
                                        tc_2d.values.shape[1], tc_2d.values.shape[2]
                                    ).T,
                                ] = np.nan

                                units = tc_2d.unit.to_numpy()
                                tc_dict = {
                                    u: tc_2d[i].to_numpy().T
                                    for i, u in enumerate(units)
                                }

                                first_tc = list(tc_dict.values())[0]
                                assembly_rate_map = np.zeros_like(first_tc)
                                w_sum = 0.0

                                for m_i in members_idx:
                                    if m_i in tc_dict:
                                        w_val = best_w[m_i]
                                        assembly_rate_map += w_val * tc_dict[m_i]
                                        w_sum += w_val

                                if w_sum > 0:
                                    assembly_rate_map /= w_sum

                    elif map_type == "rs_peaks":
                        benchenane_th = np.nanmean(
                            base_tsd_for_th.values
                        ) + threshold_sd * np.nanstd(base_tsd_for_th.values)
                        rs_target = best_rs_tsd.restrict(target_ep)

                        if len(rs_target) > 0:
                            dt = np.median(np.diff(rs_target.times()))
                            min_distance = max(1, int(0.1 / dt))
                            peak_idxs, _ = find_peaks(
                                rs_target.values,
                                height=benchenane_th,
                                distance=min_distance,
                            )

                            if len(peak_idxs) > 5:
                                peak_times = rs_target.times()[peak_idxs]
                                rs_events = TsGroup({0: Ts(t=peak_times)})
                                tc_2d = compute_tuning_curves(
                                    data=rs_events,
                                    features=pos_tsd,
                                    epochs=target_ep,
                                    bins=n_bins_2d,
                                    range=[(0, 1), (0, 1)],
                                )
                                tc_2d = tc_2d.copy()
                                tc_2d.values = gaussian_filter_nan(
                                    tc_2d.values, sigma=(0, 1, 1)
                                )
                                assembly_rate_map = tc_2d.values[0].T
                            else:
                                assembly_rate_map = np.zeros((n_bins_2d, n_bins_2d))
                        else:
                            assembly_rate_map = np.zeros((n_bins_2d, n_bins_2d))

                        assembly_rate_map[
                            ~results.get_allowed_mask_for_bin_size(
                                assembly_rate_map.shape[0], assembly_rate_map.shape[1]
                            )
                        ] = np.nan

                    elif map_type == "rs_continuous":
                        rs_target = best_rs_tsd.restrict(target_ep)
                        if len(rs_target) > 0:
                            tc_2d = compute_tuning_curves(
                                data=rs_target,
                                features=pos_tsd,
                                epochs=target_ep,
                                bins=n_bins_2d,
                                range=[(0, 1), (0, 1)],
                            )
                            tc_2d.values = gaussian_filter_nan(
                                tc_2d.values, sigma=(0, 1, 1)
                            )
                            assembly_rate_map = tc_2d.values[0].T
                        else:
                            assembly_rate_map = np.zeros((n_bins_2d, n_bins_2d))

                        mask = ~results.get_allowed_mask_for_bin_size(
                            assembly_rate_map.shape[0], assembly_rate_map.shape[1]
                        )
                        assembly_rate_map[mask] = np.nan

                    else:
                        raise ValueError(
                            f"Unknown map_type '{map_type}'. Must be 'weights', 'rs_peaks', or 'rs_continuous'."
                        )

                    if assembly_rate_map is not None:
                        max_rate = np.nanmax(assembly_rate_map)
                        if max_rate > 0:
                            assembly_rate_map /= max_rate

                        if assembly_rate_map.shape == (n_bins_2d, n_bins_2d):
                            if "PAG" in manipe:
                                spatial_maps_by_group["PAG"]["maps"].append(
                                    assembly_rate_map
                                )
                                spatial_maps_by_group["PAG"]["mice"].append(mouse_name)
                            elif "MFB" in manipe:
                                spatial_maps_by_group["MFB"]["maps"].append(
                                    assembly_rate_map
                                )
                                spatial_maps_by_group["MFB"]["mice"].append(mouse_name)
                        else:
                            print(
                                f"Skipping {session_id} 2D map: expected ({n_bins_2d}, {n_bins_2d}), got {assembly_rate_map.shape}"
                            )

                except Exception as e:
                    print(f"Error computing 2D maps for {session_id}: {e}")
                    raise e

                # =====================================================================
                # REPRESENTATIVE EXAMPLE (TOP ROW + COLUMN 4)
                # =====================================================================
                if not example_plotted and (
                    example_mouse is None or example_mouse == mouse_name
                ):
                    ax_ex1 = fig.add_subplot(gs[0, 0])
                    ax_ex2 = fig.add_subplot(gs[0, 1:3], sharey=ax_ex1)
                    ax_ex3 = fig.add_subplot(gs[0, 3], sharey=ax_ex1)

                    session_keys = ["pre_sleep", "cond", "post_sleep"]
                    session_axes = [ax_ex1, ax_ex2, ax_ex3]
                    session_titles = ["Pre-Sleep", "Conditioning", "Post-Sleep"]
                    session_events = [
                        [
                            ("sleepwake", "deepskyblue", "Wake"),
                            ("ripples", "gray", "Ripples"),
                        ],
                        [("stim", "crimson", "Stim"), ("ripples", "gray", "Ripples")],
                        [
                            ("sleepwake", "deepskyblue", "Wake"),
                            ("ripples", "gray", "Ripples"),
                        ],
                    ]

                    all_rs_vals = []
                    for s_key in session_keys:
                        ep_s = epochs.get(s_key)
                        if ep_s is not None and len(ep_s) > 0:
                            all_rs_vals.extend(best_rs_tsd.restrict(ep_s).values)

                    if len(all_rs_vals) > 0:
                        y_min = np.nanpercentile(all_rs_vals, 0.1)
                        y_max = np.nanpercentile(all_rs_vals, 99.8)
                    else:
                        y_min, y_max = 0.0, 1.0

                    y_span = max(y_max - y_min, 1e-3)
                    trace_ylim = [y_min - 0.05 * y_span, y_max + 0.35 * y_span]
                    benchenane_th = np.nanmean(
                        base_tsd_for_th.values
                    ) + threshold_sd * np.nanstd(base_tsd_for_th.values)

                    bar_thickness = 0.08 * y_span
                    bar_spacing = 0.11 * y_span

                    for ax, s_key, s_title, events_def in zip(
                        session_axes, session_keys, session_titles, session_events
                    ):
                        ep_sess = epochs.get(s_key)
                        if ep_sess is None or len(ep_sess) == 0:
                            ax.text(
                                0.5,
                                0.5,
                                f"No {s_title} Data in {s_key}",
                                ha="center",
                                va="center",
                            )
                            continue

                        sig = best_rs_tsd.restrict(ep_sess)
                        t0 = sig.times()[0]
                        t_rel = (sig.times() - t0) / 60.0

                        ax.plot(t_rel, sig.values, color="black", lw=0.7, alpha=0.85)
                        ax.axhline(
                            benchenane_th,
                            color="red",
                            linestyle="--",
                            lw=1.2,
                            alpha=0.85,
                            label=f"Thresh ({threshold_sd}SD)",
                        )

                        for e_idx, (sub_k, col, label_name) in enumerate(events_def):
                            bar_y = y_max + 0.04 * y_span + e_idx * bar_spacing
                            try:
                                sub_int = ep_sess.intersect(
                                    get_sub_intervals(sub_k, results)
                                )
                                bar_segments = [
                                    ((st - t0) / 60.0, (en - st) / 60.0)
                                    for st, en in zip(sub_int.start, sub_int.end)
                                ]
                                if len(bar_segments) > 0:
                                    ax.broken_barh(
                                        bar_segments,
                                        (bar_y, bar_thickness),
                                        facecolors=col,
                                        edgecolor="black",
                                        linewidth=0.5,
                                        alpha=0.9,
                                        label=label_name,
                                    )
                            except Exception:
                                pass

                        ax.set_title(
                            f"{s_title} ({mouse_name} — PC{best_pc} on {dict_name})",
                            fontweight="bold",
                        )
                        ax.set_xlabel("Time (min)")
                        ax.set_xlim(0, t_rel[-1])
                        ax.grid(alpha=0.25, linestyle=":")

                        handles, labels = ax.get_legend_handles_labels()
                        by_label = dict(zip(labels, handles))
                        if by_label:
                            ax.legend(
                                by_label.values(),
                                by_label.keys(),
                                loc="upper right",
                                frameon=True,
                                fontsize=8,
                            )

                    ax_ex1.set_ylim(trace_ylim)
                    ax_ex1.set_ylabel("Reactivation Strength (R)")
                    ax_ex2.tick_params(left=False, labelleft=False)
                    ax_ex3.tick_params(left=False, labelleft=False)

                    # =================================================================
                    # COLUMN 4: MECHANISTIC CELL-LEVEL COLUMN
                    # (Partitioned cleanly across the rows in column 4)
                    # =================================================================
                    sort_order = np.argsort(best_w)[::-1]
                    sorted_weights = best_w[sort_order]
                    n_c = len(sorted_weights)

                    # Subdivide available rows in col 4:
                    # Row 0: Weights Barplot
                    ax_weights = fig.add_subplot(gs[0, 4])
                    bar_cols = ["red" if w > th_w else "black" for w in sorted_weights]
                    ax_weights.barh(
                        range(n_c), sorted_weights, color=bar_cols, height=0.8
                    )
                    ax_weights.axvline(0, color="gray", linestyle="--", lw=0.8)
                    ax_weights.axvline(
                        th_w, color="red", linestyle=":", lw=1.2, label=r"$1/\sqrt{N}$"
                    )
                    ax_weights.set_ylabel("Cells (Sorted by Weight)")
                    ax_weights.set_xlabel("PC Weight")
                    ax_weights.set_title(
                        f"Cell Weights (PC {best_pc})\nRed = {np.sum(best_w > th_w)} Core Members",
                        fontweight="bold",
                    )
                    ax_weights.invert_yaxis()
                    ax_weights.legend(loc="lower right", fontsize=8)

                    # Row 1: Wake Raster + RS
                    if n_rows > 1:
                        gs_raster_wake = gs[1, 4].subgridspec(
                            2, 1, height_ratios=[2, 1]
                        )
                        ax_raster_wake = fig.add_subplot(gs_raster_wake[0, 0])
                        ax_rs_wake = fig.add_subplot(
                            gs_raster_wake[1, 0], sharex=ax_raster_wake
                        )
                    else:
                        ax_raster_wake, ax_rs_wake = None, None

                    # Row 2: Sleep Raster + RS
                    if n_rows > 2:
                        gs_raster_sleep = gs[2, 4].subgridspec(
                            2, 1, height_ratios=[2, 1]
                        )
                        ax_raster_sleep = fig.add_subplot(gs_raster_sleep[0, 0])
                        ax_rs_sleep = fig.add_subplot(
                            gs_raster_sleep[1, 0], sharex=ax_raster_sleep
                        )
                    else:
                        ax_raster_sleep, ax_rs_sleep = None, None

                    # Remaining row or last row: 1D Spatial Tuning Heatmap
                    last_col4_row = min(3, n_rows - 1)
                    ax_tuning = (
                        fig.add_subplot(gs[last_col4_row, 4])
                        if last_col4_row > 0
                        else None
                    )

                    def plot_peak_raster(ax, t_ev, q_tsd, title):
                        event_window = IntervalSet(
                            start=[float(t_ev) - 1.0], end=[float(t_ev) + 1.0]
                        )
                        q_snippet = q_tsd.restrict(event_window)
                        q_sorted = q_snippet.values[:, sort_order]
                        t_local_s = q_snippet.times() - t_ev
                        for c_i in range(n_c):
                            spk_mask = q_sorted[:, c_i] > 0
                            if np.any(spk_mask):
                                ax.vlines(
                                    t_local_s[spk_mask],
                                    c_i - 0.6,
                                    c_i + 0.6,
                                    color="crimson"
                                    if sorted_weights[c_i] > th_w
                                    else "black",
                                    lw=2.5,
                                )
                        ax.set_ylim(-0.5, n_c - 0.5)
                        ax.invert_yaxis()
                        ax.set_xlabel("Time from Replay Peak (s)")
                        ax.set_ylabel("Cells (Sorted)")
                        ax.set_title(title, fontweight="bold")

                    def plot_peak_rs(ax, t_ev, rs_tsd, title=None):
                        event_window = IntervalSet(
                            start=[float(t_ev) - 1.0], end=[float(t_ev) + 1.0]
                        )
                        rs_snippet = rs_tsd.restrict(event_window)
                        t_local_s = rs_snippet.times() - t_ev
                        ax.plot(t_local_s, rs_snippet.values, color="black", lw=1.2)
                        ax.set_xlabel("Time from Replay Peak (s)")
                        ax.set_ylabel("RS")
                        if title:
                            ax.set_title(title, fontweight="bold")

                    # Wake CRCA Raster
                    if ax_raster_wake is not None:
                        ep_cond = epochs.get("cond")
                        if ep_cond is not None:
                            rs_cond = best_rs_tsd.restrict(ep_cond)
                            above_th_cond = rs_cond.threshold(benchenane_th)
                            if len(above_th_cond) > 0:
                                t_event_wake = above_th_cond.times()[
                                    np.argmax(above_th_cond.values)
                                ]
                                q_core = TsGroup(
                                    {
                                        num: results.DataHelper.get_spike_data()[id]
                                        for num, id in enumerate(data["cell_ids"])
                                    }
                                ).count(0.01)
                                plot_peak_raster(
                                    ax_raster_wake,
                                    t_event_wake,
                                    q_tsd=q_core,
                                    title=f"Max Wake RS Event\n({mouse_name} Cond)",
                                )
                                plot_peak_rs(ax_rs_wake, t_event_wake, rs_cond)
                                ax_raster_wake.tick_params(axis="x", labelbottom=False)
                                ax_raster_wake.set_xlabel("")
                            else:
                                ax_raster_wake.text(
                                    0.5,
                                    0.5,
                                    "No Cond Event Found",
                                    ha="center",
                                    va="center",
                                )

                    # Sleep CRCA Raster
                    if ax_raster_sleep is not None:
                        try:
                            ep_sleep_tgt = epochs.get("post_sleep")
                            if ep_sleep_tgt is not None:
                                rs_sleep = best_rs_tsd.restrict(ep_sleep_tgt)
                                above_th_sleep = rs_sleep.threshold(benchenane_th)
                                if len(above_th_sleep) > 0:
                                    t_event_sleep = above_th_sleep.times()[
                                        np.argmax(above_th_sleep.values)
                                    ]
                                    q_core = TsGroup(
                                        {
                                            num: results.DataHelper.get_spike_data()[id]
                                            for num, id in enumerate(data["cell_ids"])
                                        }
                                    ).count(0.01)
                                    plot_peak_raster(
                                        ax_raster_sleep,
                                        t_event_sleep,
                                        q_tsd=q_core,
                                        title=f"Max Sleep RS Event\n({mouse_name} PostSleep)",
                                    )
                                    plot_peak_rs(ax_rs_sleep, t_event_sleep, rs_sleep)
                                    ax_raster_sleep.tick_params(
                                        axis="x", labelbottom=False
                                    )
                                    ax_raster_sleep.set_xlabel("")
                                else:
                                    ax_raster_sleep.text(
                                        0.5,
                                        0.5,
                                        "No Sleep Event Found",
                                        ha="center",
                                        va="center",
                                    )
                        except Exception as e:
                            ax_raster_sleep.text(
                                0.5,
                                0.5,
                                f"Raster Error: {str(e)[:25]}",
                                ha="center",
                                va="center",
                            )

                    # 1D Spatial Rate Maps Heatmap
                    if ax_tuning is not None:
                        lin_pos = data.get("positions", {}).get("linear", None)
                        pos_time = data.get("positions", {}).get("time", None)

                        if lin_pos is not None and pos_time is not None:
                            lin_pos = lin_pos.flatten()
                            pos_time = pos_time.flatten()
                            lin_tsd = Tsd(t=pos_time, d=lin_pos)

                            ts_dict_all = {}
                            q_tsd = TsGroup(
                                {
                                    id: results.DataHelper.get_spike_data()[id]
                                    for id in data["cell_ids"]
                                }
                            ).count(0.01)
                            for i, c_i in enumerate(sort_order):
                                spks_idx = q_tsd.values[:, c_i] > 0
                                ts_dict_all[i] = Ts(t=q_tsd.index[spks_idx])

                            tsgroup_all = TsGroup(ts_dict_all)
                            tc_1d = compute_tuning_curves(
                                data=tsgroup_all,
                                features=lin_tsd,
                                epochs=target_ep,
                                bins=50,
                                range=(0, 1),
                            )
                            tc_1d.values = gaussian_filter_nan(
                                tc_1d.values, sigma=(0, 2)
                            )
                            tc_1d.values = results.normalize_tuning_curves(
                                tc_1d.values, method="minmax", return_cmap=False
                            )
                            rate_maps = tc_1d.values

                            im_pf = ax_tuning.imshow(
                                rate_maps,
                                aspect="auto",
                                cmap="viridis",
                                extent=[0, 1, n_c - 0.5, -0.5],
                            )
                            fig.colorbar(
                                im_pf,
                                ax=ax_tuning,
                                label="Norm Firing Rate",
                                fraction=0.046,
                            )
                            ax_tuning.axvline(
                                0.2,
                                color="red",
                                linestyle="--",
                                label="Shock/Stim Zone",
                            )
                            ax_tuning.axhline(
                                np.sum(best_w > th_w) - 0.5,
                                color="white",
                                linestyle="--",
                                label="Core Boundary",
                            )
                            ax_tuning.set_xlabel(
                                "Linearized Position (0=Shock, 1=Safe)"
                            )
                            ax_tuning.set_ylabel("Cells (Sorted by Weight)")
                            ax_tuning.set_title(
                                f"Example 1D Fields ({example_mouse})\n(Top {np.sum(best_w > th_w)} = Core Members)",
                                fontweight="bold",
                            )
                            ax_tuning.legend(loc="lower center", fontsize=8)
                        else:
                            ax_tuning.text(
                                0.5,
                                0.5,
                                "No Linear Position Data",
                                ha="center",
                                va="center",
                            )

                    example_plotted = True

            df = pd.DataFrame(scatter_data).dropna(
                subset=[
                    "Score_Awake",
                    "Score_Sleep",
                    "Delta_Latency",
                    "Delta_Occupancy",
                ]
            )
            if df.empty:
                continue

            valid_groups = [g for g in df["Group"].unique() if g in group_colors]
            for g in df["Group"].unique():
                if g not in group_colors:
                    group_colors[g] = "gray"

            slope, intercept = np.polyfit(df["Score_Awake"], df["Score_Sleep"], 1)
            df["Distance_to_Fit"] = (
                df["Score_Sleep"] - (slope * df["Score_Awake"] + intercept)
            ) / np.sqrt(slope**2 + 1)

            row_lat = 1 + d_idx * 2
            row_occ = 1 + (d_idx * 2) + 1

            label_metric = (
                f"Event Rate > {threshold_sd}SD (Hz)"
                if rs_metric == "rate"
                else f"{rs_metric.upper()} RS"
            )

            def plot_panel(ax, x_var, y_var, title, x_label, y_label):
                sns.scatterplot(
                    data=df,
                    x=x_var,
                    y=y_var,
                    hue="Group",
                    s=120,
                    alpha=0.8,
                    palette=group_colors,
                    edgecolor="black",
                    legend=False,
                    ax=ax,
                )
                leg = []
                for group in valid_groups:
                    g_df = df[df["Group"] == group]
                    if len(g_df) >= 3:
                        rho, pval = spearmanr(g_df[x_var], g_df[y_var])
                        c = group_colors[group]
                        sns.regplot(
                            data=g_df,
                            x=x_var,
                            y=y_var,
                            scatter=False,
                            color=c,
                            line_kws={"linestyle": "-", "alpha": 0.8},
                            ax=ax,
                        )
                        leg.append(
                            Patch(
                                color=c,
                                label=rf"{group} ($\rho$={rho:.2f}, p={pval:.2f})",
                            )
                        )
                if leg:
                    ax.legend(handles=leg, loc="best", fontsize=8)
                ax.set_title(title, fontweight="bold")
                ax.set_xlabel(x_label)
                ax.set_ylabel(y_label)

            # Row 1: Latency (Properly passing existing axes for sharey)
            ax_lat_0 = fig.add_subplot(gs[row_lat, 0])
            ax_lat_1 = fig.add_subplot(gs[row_lat, 1], sharey=ax_lat_0)
            ax_lat_2 = fig.add_subplot(gs[row_lat, 2], sharey=ax_lat_0)
            ax_lat = [ax_lat_0, ax_lat_1, ax_lat_2]

            plot_panel(
                ax_lat[0],
                "Score_Awake",
                "Delta_Latency",
                rf"[{dict_name}] Awake vs Latency",
                f"{label_metric} ({str_awake})",
                r"$\Delta$ Latency (s)",
            )
            plot_panel(
                ax_lat[1],
                "Score_Sleep",
                "Delta_Latency",
                rf"[{dict_name}] Sleep vs Latency",
                f"{label_metric} ({str_sleep})",
                "",
            )
            plot_panel(
                ax_lat[2],
                "Distance_to_Fit",
                "Delta_Latency",
                rf"[{dict_name}] Surplus vs Latency",
                f"Distance to Fit (more=sleep {rs_metric}RS was stronger)",
                "",
            )
            ax_lat[2].axvline(0, color="k", linestyle="--", alpha=0.3)
            ax_lat[1].tick_params(left=False, labelleft=False)
            ax_lat[2].tick_params(left=False, labelleft=False)

            # Row 2: Occupancy (Properly passing existing axes for sharey)
            ax_occ_0 = fig.add_subplot(gs[row_occ, 0])
            ax_occ_1 = fig.add_subplot(gs[row_occ, 1], sharey=ax_occ_0)
            ax_occ_2 = fig.add_subplot(gs[row_occ, 2], sharey=ax_occ_0)
            ax_occ = [ax_occ_0, ax_occ_1, ax_occ_2]

            plot_panel(
                ax_occ[0],
                "Score_Awake",
                "Delta_Occupancy",
                rf"[{dict_name}] Awake vs Occupancy",
                f"{label_metric} ({str_awake})",
                r"$\Delta$ Occupancy (%)",
            )
            plot_panel(
                ax_occ[1],
                "Score_Sleep",
                "Delta_Occupancy",
                rf"[{dict_name}] Sleep vs Occupancy",
                f"{label_metric} ({str_sleep})",
                "",
            )
            plot_panel(
                ax_occ[2],
                "Distance_to_Fit",
                "Delta_Occupancy",
                rf"[{dict_name}] Surplus vs Occupancy",
                f"Distance to Fit (more=sleep {rs_metric}RS was stronger)",
                "",
            )
            ax_occ[2].axvline(0, color="k", linestyle="--", alpha=0.3)
            ax_occ[1].tick_params(left=False, labelleft=False)
            ax_occ[2].tick_params(left=False, labelleft=False)

            # Column 3: Group-Specific 2D Spatial Assembly Maps
            ax_pag_map = fig.add_subplot(gs[row_lat, 3])
            if len(spatial_maps_by_group["PAG"]["maps"]) > 0:
                pag_maps = np.stack(spatial_maps_by_group["PAG"]["maps"], axis=0)
                valid_bins = np.all(~np.isnan(pag_maps), axis=0)
                avg_pag = np.full(pag_maps.shape[1:], np.nan)
                avg_pag[valid_bins] = np.mean(pag_maps[:, valid_bins], axis=0)
                im_pag = ax_pag_map.imshow(
                    avg_pag,
                    origin="lower",
                    extent=global_extent,
                    cmap="Reds",
                    aspect="auto",
                )
                fig.colorbar(
                    im_pag, ax=ax_pag_map, label="Assembly Peak", fraction=0.046
                )
                ax_pag_map.set_title(
                    f"[{dict_name}] PAG {pf_dict[map_type]}\n(Core Members Only, N={len(spatial_maps_by_group['PAG']['maps'])})",
                    fontweight="bold",
                    color="darkred",
                )
            else:
                ax_pag_map.text(
                    0.5, 0.5, "No PAG Data", ha="center", va="center", color="gray"
                )
            ax_pag_map.set_xlabel("X")
            ax_pag_map.set_ylabel("Y")

            ax_mfb_map = fig.add_subplot(gs[row_occ, 3])
            if len(spatial_maps_by_group["MFB"]["maps"]) > 0:
                mfb_map = np.stack(spatial_maps_by_group["MFB"]["maps"], axis=0)
                valid_bins = np.all(~np.isnan(mfb_map), axis=0)
                avg_mfb = np.full(mfb_map.shape[1:], np.nan)
                avg_mfb[valid_bins] = np.mean(mfb_map[:, valid_bins], axis=0)
                im_mfb = ax_mfb_map.imshow(
                    avg_mfb,
                    origin="lower",
                    extent=global_extent,
                    cmap="Greens",
                    aspect="auto",
                )
                fig.colorbar(
                    im_mfb, ax=ax_mfb_map, label="Norm Assembly Peak", fraction=0.046
                )
                ax_mfb_map.set_title(
                    f"[{dict_name}] MFB {pf_dict[map_type]}\n(Core Members Only, N={len(spatial_maps_by_group['MFB']['maps'])})",
                    fontweight="bold",
                    color="darkgreen",
                )
            else:
                ax_mfb_map.text(
                    0.5, 0.5, "No MFB Data", ha="center", va="center", color="gray"
                )
            ax_mfb_map.set_xlabel("X")
            ax_mfb_map.set_ylabel("Y")
            full_spatial_maps_by_group.append(spatial_maps_by_group)

        fig.suptitle(
            f"Subnetworks activation and link with behavior. Metric={rs_metric.capitalize()}.\n"
            f"2D Place Fields are computed with {map_type} on {map_epoch} epochs."
        )
        sns.despine()
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            file_name = f"consolidation_dynamics_{'_'.join(dict_names).replace(' ', '')}_{rs_metric}_{awake_phase}_{sleep_phase}_{map_type}_{map_epoch}.png"
            fig.savefig(os.path.join(save_dir, file_name))
        plt.show()

        if plot_individual_maps:
            for dict_name, spatial_maps_by_group in zip(
                dict_names, full_spatial_maps_by_group
            ):
                for group_key, group_data in spatial_maps_by_group.items():
                    maps = group_data["maps"]
                    mice = group_data["mice"]
                    n_maps = len(maps)

                    if n_maps == 0:
                        continue

                    cols = min(5, n_maps)
                    rows = int(np.ceil(n_maps / cols))
                    fig_indiv, axes_indiv = plt.subplots(
                        rows, cols, figsize=(4 * cols, 4 * rows)
                    )

                    if rows == 1 and cols == 1:
                        axes_indiv = [axes_indiv]
                    else:
                        axes_indiv = axes_indiv.flatten()

                    cmap = "Reds" if group_key == "PAG" else "Greens"

                    for idx, (m_map, m_name) in enumerate(zip(maps, mice)):
                        ax_indiv = axes_indiv[idx]
                        im = ax_indiv.imshow(
                            m_map,
                            origin="lower",
                            extent=[0, 1, 0, 1],
                            cmap=cmap,
                            aspect="auto",
                        )
                        fig_indiv.colorbar(im, ax=ax_indiv, fraction=0.046)
                        ax_indiv.set_title(f"{m_name}")

                    for idx in range(n_maps, len(axes_indiv)):
                        axes_indiv[idx].axis("off")

                    fig_indiv.suptitle(
                        f"[{dict_name}] Individual 2D {pf_dict[map_type]} on {map_epoch} epochs - {group_key}",
                        fontweight="bold",
                        fontsize=16,
                    )
                    plt.tight_layout()
                    if save_dir is not None:
                        os.makedirs(save_dir, exist_ok=True)
                        file_name = f"assembly_activation_map_{'_'.join(dict_names).replace(' ', '')}_{dict_name}_{group_key}_{rs_metric}_{awake_phase}_{sleep_phase}_{map_type}_{map_epoch}.png"
                        fig_indiv.savefig(os.path.join(save_dir, file_name))
                    plt.show()

    def _extract_pooled_ripple_data(
        self,
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        renorm=False,
        redo=False,
        df=None,
    ):
        """
        Internal helper to aggregate ripple timestamps, predictions, and indices across the entire cohort.
        Returns both integer index arrays (for scatters) and boolean indicator arrays (for density plots).
        """
        from warnings import warn

        import numpy as np

        print("Extracting pooled ripple data across the cohort...")
        print(f"{renorm=}")

        df = (
            self.results_df.copy().reset_index(drop=False)
            if df is None
            else df.copy().reset_index(drop=False)
        )

        if suffixes is not None:
            suffix_tags = [s.strip("_") for s in suffixes]
        else:
            suffix_tags = df["phase"].unique().tolist()

        if nameExps is not None:
            df = df[df["nameExp"].isin(nameExps)]

        if winMS_list is not None:
            df = df[df["winMS"].isin(winMS_list)]
        else:
            winMS_list = sorted(df["winMS"].unique().tolist())

        formatted_suffixes = [f"_{p}" for p in suffix_tags]

        pooled_linpred = {suff: [] for suff in formatted_suffixes}
        pooled_maxp = {suff: [] for suff in formatted_suffixes}
        pooled_entropy = {suff: [] for suff in formatted_suffixes}
        pooled_times = {suff: [] for suff in formatted_suffixes}
        pooled_time_dist = {suff: [] for suff in formatted_suffixes}
        pooled_ripple_idx = {suff: [] for suff in formatted_suffixes}
        pooled_ripple_indicators = {suff: [] for suff in formatted_suffixes}

        grouped = df.groupby(["phase", "winMS"])
        print(f"Suffixes to process: {suffix_tags}")

        for phase in suffix_tags:
            suff = f"_{phase}"
            is_sleep = "sleep" in suff.lower()

            for ws in winMS_list:
                # Initialize per-window accumulation buffers cleanly for EVERY iteration
                (
                    win_linpred,
                    win_maxp,
                    win_entropy,
                    win_times,
                    win_time_dist,
                    win_ripple_idx,
                ) = ([], [], [], [], [], [])

                # 1. Resolve relevant rows for this (phase, ws) pair
                if (phase, ws) in grouped.groups:
                    df_win = grouped.get_group((phase, ws))
                elif is_sleep:
                    # If sleep is not an independent 'phase' row in results_df,
                    # collect unique mouse entries to query their mouse_res objects
                    df_win = (
                        df[df["winMS"] == ws]
                        .drop_duplicates(subset=["mouse_name"])
                        .copy()
                    )
                    if df_win.empty:
                        df_win = df.drop_duplicates(subset=["mouse_name"]).copy()

                else:
                    df_win = None

                if df_win is None or df_win.empty:
                    for d in [
                        pooled_linpred,
                        pooled_maxp,
                        pooled_entropy,
                        pooled_times,
                        pooled_time_dist,
                    ]:
                        d[suff].append(np.array([]))
                    pooled_ripple_idx[suff].append(np.array([], dtype=int))
                    pooled_ripple_indicators[suff].append(np.array([], dtype=bool))
                    continue

                current_offset = 0

                for _, row in df_win.iterrows():
                    mouse_res = row.get("results")
                    if mouse_res is None:
                        continue

                    # Determine time window index
                    try:
                        idWindow = mouse_res.timeWindows.index(ws)
                    except (AttributeError, ValueError, IndexError):
                        continue

                    # 2. Extract Phase Results
                    if is_sleep:
                        sleep_figs = getattr(mouse_res, "sleepFigures", None)
                        if sleep_figs is None:
                            continue

                        if (
                            not hasattr(sleep_figs, "resultsNN_phase")
                            or not sleep_figs.resultsNN_phase
                        ):
                            try:
                                sleep_figs.load_data(redo=redo)
                            except Exception as e:
                                warn(
                                    f"Could not load sleep data for {row.get('mouse_name')}: {e}"
                                )
                                continue

                        # Check for phase key variants (e.g., 'PreSleep' vs '_PreSleep')
                        phase_dict = getattr(sleep_figs, "resultsNN_phase", {})
                        res_phase = phase_dict.get(phase) or phase_dict.get(suff)

                        if res_phase is None:
                            continue

                        # Extract sleep ripples
                        sleep_figs.load_data(redo=redo)
                        sleep_ripples = getattr(sleep_figs, "ripples", None)

                        if not sleep_ripples:
                            continue

                        # Resolve ripple key variants
                        id_close_dict = sleep_ripples.get(
                            "idCloseRipplesInWake"
                        ) or sleep_ripples.get("idCloseRipples", {})
                        time_dist_dict = sleep_ripples.get("timeDistToRipples", {})

                        rip_idx_seq = id_close_dict.get(phase) or id_close_dict.get(
                            suff
                        )
                        time_dist_seq = time_dist_dict.get(phase) or time_dist_dict.get(
                            suff
                        )

                        if rip_idx_seq is None or time_dist_seq is None:
                            continue

                        try:
                            rip_idx = rip_idx_seq[idWindow]
                            time_dist = time_dist_seq[idWindow]
                        except (IndexError, TypeError):
                            continue

                    else:
                        # Standard wake loading
                        if not getattr(mouse_res, "ripples", None) or redo:
                            try:
                                mouse_res.load_ripples(redo=redo)
                            except Exception as e:
                                print(
                                    f"Skipping ripples for {row.get('mouse_name')}: {e}"
                                )
                                continue

                        phase_dict = getattr(mouse_res, "resultsNN_phase", {})
                        res_phase = phase_dict.get(suff) or phase_dict.get(phase)

                        if res_phase is None:
                            continue

                        try:
                            rip_idx = mouse_res.ripples["idCloseRipplesInWake"][suff][
                                idWindow
                            ]
                            time_dist = mouse_res.ripples["timeDistToRipples"][suff][
                                idWindow
                            ]
                        except (KeyError, IndexError, TypeError):
                            continue

                    # 3. Extract Metric Arrays
                    try:
                        l_pred = res_phase["linearPred"][idWindow]
                        maxp = res_phase.get("maxp", res_phase.get("predLoss"))[
                            idWindow
                        ]
                        hn = res_phase.get("entropy", res_phase.get("predLoss"))[
                            idWindow
                        ]
                        times = res_phase["times"][idWindow]
                    except (KeyError, IndexError, TypeError):
                        continue

                    if maxp is None or len(maxp) == 0:
                        continue

                    l_pred = np.array(l_pred).flatten()
                    maxp = np.array(maxp).flatten()
                    hn = np.array(hn).flatten()
                    times = np.array(times).flatten()
                    time_dist = np.array(time_dist).flatten()
                    rip_idx = np.array(rip_idx).flatten()

                    if renorm:
                        maxp_min, maxp_ptp = np.nanmin(maxp), np.ptp(maxp)
                        hn_min, hn_ptp = np.nanmin(hn), np.ptp(hn)

                        if maxp_ptp > 0:
                            maxp = (maxp - maxp_min) / maxp_ptp
                        if hn_ptp > 0:
                            hn = (hn - hn_min) / hn_ptp

                    win_linpred.append(l_pred)
                    win_maxp.append(maxp)
                    win_entropy.append(hn)
                    win_times.append(times)
                    win_time_dist.append(time_dist)

                    win_ripple_idx.append(rip_idx + current_offset)
                    current_offset += len(maxp)

                # 4. Pool arrays across all mice for this window
                if win_maxp:
                    pooled_linpred[suff].append(np.concatenate(win_linpred))
                    pooled_maxp[suff].append(np.concatenate(win_maxp))
                    pooled_entropy[suff].append(np.concatenate(win_entropy))
                    pooled_times[suff].append(np.concatenate(win_times))
                    pooled_time_dist[suff].append(np.concatenate(win_time_dist))

                    concatenated_idx = np.concatenate(win_ripple_idx)
                    pooled_ripple_idx[suff].append(concatenated_idx)

                    isRipple = np.zeros(current_offset, dtype=bool)
                    valid_idx = concatenated_idx[concatenated_idx < current_offset]
                    isRipple[valid_idx] = True
                    pooled_ripple_indicators[suff].append(isRipple)
                else:
                    for d in [
                        pooled_linpred,
                        pooled_maxp,
                        pooled_entropy,
                        pooled_times,
                        pooled_time_dist,
                    ]:
                        d[suff].append(np.array([]))
                    pooled_ripple_idx[suff].append(np.array([], dtype=int))
                    pooled_ripple_indicators[suff].append(np.array([], dtype=bool))

        return (
            pooled_linpred,
            pooled_maxp,
            pooled_entropy,
            pooled_times,
            pooled_time_dist,
            pooled_ripple_idx,
            pooled_ripple_indicators,
            formatted_suffixes,
            winMS_list,
        )

    def plot_cohort_ripple_density_vs_confidence(
        self,
        metric="maxp",
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        log_scale=False,
        save=True,
        folder=None,
    ):
        from neuroencoders.resultAnalysis import ripple_analysis_utils

        folder = folder or getattr(self, "folderFigures", None)

        # Unpack 9 elements: notice the 7th element is the boolean array
        (
            _,
            pooled_maxp,
            pooled_entropy,
            _,
            _,
            _,
            pooled_ripple_indicators,
            formatted_suffixes,
            time_windows,
        ) = self._extract_pooled_ripple_data(
            suffixes=suffixes, nameExps=nameExps, winMS_list=winMS_list
        )

        predloss_data = pooled_maxp if metric == "maxp" else pooled_entropy

        if log_scale:
            ripple_analysis_utils.plot_ripple_density_log_vs_confidence(
                predloss_dict=predloss_data,
                ripple_indicators_dict=pooled_ripple_indicators,
                time_windows=time_windows,
                epoch_labels=formatted_suffixes,
                folder_figures=folder if save else None,
            )
        else:
            ripple_analysis_utils.plot_ripple_density_vs_confidence(
                predloss_dict=predloss_data,
                ripple_indicators_dict=pooled_ripple_indicators,
                time_windows=time_windows,
                epoch_labels=formatted_suffixes,
                folder_figures=folder if save else None,
                metric=metric,
            )

    def plot_cohort_ripples_scatter_position_lossPred(
        self,
        metric="maxp",
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        save=True,
        folder=None,
    ):
        from neuroencoders.resultAnalysis import ripple_analysis_utils

        folder = folder or getattr(self, "folderFigures", None)

        (
            pooled_linpred,
            pooled_maxp,
            pooled_entropy,
            _,
            _,
            pooled_ripple_idx,  # Integer indices for scatter
            _,
            formatted_suffixes,
            time_windows,
        ) = self._extract_pooled_ripple_data(
            suffixes=suffixes, nameExps=nameExps, winMS_list=winMS_list
        )

        predloss_data = pooled_maxp if metric == "maxp" else pooled_entropy

        ripple_analysis_utils.plot_ripple_position_vs_losspredict(
            linpred_dict=pooled_linpred,
            predloss_dict=predloss_data,
            ripple_indices_dict=pooled_ripple_idx,
            time_windows=time_windows,
            epoch_labels=formatted_suffixes,
            folder_figures=folder if save else None,
        )

    def plot_cohort_ripples_scatter_time_lossPred(
        self,
        metric="maxp",
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        save=True,
        folder=None,
    ):
        from neuroencoders.resultAnalysis import ripple_analysis_utils

        folder = folder or getattr(self, "folderFigures", None)

        (
            _,
            pooled_maxp,
            pooled_entropy,
            pooled_times,
            _,
            pooled_ripple_idx,
            _,
            formatted_suffixes,
            time_windows,
        ) = self._extract_pooled_ripple_data(
            suffixes=suffixes, nameExps=nameExps, winMS_list=winMS_list
        )

        predloss_data = pooled_maxp if metric == "maxp" else pooled_entropy

        ripple_analysis_utils.plot_ripple_time_vs_losspredict(
            time_dict=pooled_times,
            predloss_dict=predloss_data,
            ripple_indices_dict=pooled_ripple_idx,
            time_windows=time_windows,
            epoch_labels=formatted_suffixes,
            folder_figures=folder if save else None,
        )

    def plot_cohort_ripples_final_figure(
        self,
        metric="maxp",
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        window=0.4,
        renorm: bool = True,
        redo: bool = False,
        save=True,
        folder=None,
        df: Optional[pd.DataFrame] = None,
    ):
        from neuroencoders.resultAnalysis import ripple_analysis_utils

        folder = folder or getattr(self, "folderFigures", None)

        (
            _,
            pooled_maxp,
            pooled_entropy,
            _,
            pooled_time_dist,
            _,
            _,
            formatted_suffixes,
            time_windows,
        ) = self._extract_pooled_ripple_data(
            suffixes=suffixes,
            nameExps=nameExps,
            winMS_list=winMS_list,
            renorm=renorm,
            redo=redo,
            df=df,
        )

        predloss_data = pooled_maxp if metric == "maxp" else pooled_entropy

        ripple_analysis_utils.plot_ripple_time_distance_vs_losspredict(
            time_distance_dict=pooled_time_dist,
            predloss_dict=predloss_data,
            time_windows=time_windows,
            epoch_labels=formatted_suffixes,
            folder_figures=folder if save else None,
            window=window,
            filename_prefix="cohort_lossWakeRipples",
        )

    def plot_cohort_ripples_boxplot(
        self,
        metric="maxp",
        suffixes=None,
        nameExps=None,
        winMS_list=None,
        ripple_threshold=0.4,
        renorm: bool = True,
        save=True,
        folder=None,
        df=None,
    ):
        from neuroencoders.resultAnalysis import ripple_analysis_utils

        folder = folder or getattr(self, "folderFigures", None)

        (
            _,
            pooled_maxp,
            pooled_entropy,
            _,
            pooled_time_dist,
            _,
            _,
            formatted_suffixes,
            time_windows,
        ) = self._extract_pooled_ripple_data(
            suffixes=suffixes,
            nameExps=nameExps,
            winMS_list=winMS_list,
            renorm=renorm,
            df=df,
        )

        predloss_data = pooled_maxp if metric == "maxp" else pooled_entropy

        ripple_analysis_utils.plot_ripple_vs_baseline_boxplot(
            time_distance_dict=pooled_time_dist,
            predloss_dict=predloss_data,
            time_windows=time_windows,
            epoch_labels=formatted_suffixes,
            folder_figures=folder if save else None,
            ripple_threshold=ripple_threshold,
            filename_prefix="boxplot_lossWakeRipples",
        )

    def plot_cohort_ripples_final_figure_peth(
        self,
        metric="entropy",  # or 'maxp', 'predLoss'
        suffixes=None,
        nameExps=None,
        window=1.0,  # Can now be float (e.g., 1.0) or tuple (e.g., (-0.5, 2.0))
        renorm=False,
        redo=False,
        save=True,
        folder=None,
        df=None,
    ):
        from neuroencoders.resultAnalysis import ripple_analysis_utils
        from neuroencoders.utils.global_classes import compute_gap_protected_peth

        print("Computing pooled PETH across the cohort natively...")
        folder = folder or getattr(self, "folderFigures", None)

        # 1. Start with the rich multi-indexed DataFrame
        df = self.results_df.copy() if df is None else df.copy()

        if nameExps is not None:
            df = df[df.index.get_level_values("nameExp").isin(nameExps)]

        if df.empty:
            print("No data found matching the nameExps criteria.")
            return

        # Extract unique mouse objects safely to use for sleep phases
        unique_mice = []
        seen = set()
        for m in df["results"].dropna().values:
            if id(m) not in seen:
                seen.add(id(m))
                unique_mice.append(m)

        # 2. Determine suffixes
        if suffixes is not None:
            suffix_tags = [s.strip("_") for s in suffixes]
        else:
            suffix_tags = df.index.get_level_values("phase").unique().tolist()

        formatted_suffixes = [f"_{p}" for p in suffix_tags]

        # 3. Extract dynamic time windows
        time_windows = sorted(df.index.get_level_values("winMS").unique().tolist())
        pooled_peth_dict = {
            suff: [[] for _ in time_windows] for suff in formatted_suffixes
        }
        pooled_lfp_dict = {
            suff: [[] for _ in time_windows] for suff in formatted_suffixes
        }

        if isinstance(window, (tuple, list)):
            win_min, win_max = window
        else:
            win_min, win_max = -window, window

        # 4. Iterate over phases and windows
        for phase, suff in zip(suffix_tags, formatted_suffixes):
            is_sleep = "sleep" in suff.lower()

            for win_idx, winMS in enumerate(time_windows):
                # --- Decide data source based on Wake vs Sleep ---
                if is_sleep:
                    targets = [
                        (m, None, getattr(m, "mouse_name", "Unknown"))
                        for m in unique_mice
                    ]
                else:
                    try:
                        group = df.xs((phase, winMS), level=["phase", "winMS"])
                        targets = [
                            (row.get("results"), row, idx)
                            for idx, row in group.iterrows()
                        ]
                    except KeyError:
                        continue

                # --- Process targets ---
                for mouse_res, row, idx in targets:
                    if mouse_res is None:
                        continue

                    target_obj = (
                        getattr(mouse_res, "sleepFigures", None)
                        if is_sleep
                        else mouse_res
                    )
                    if target_obj is None:
                        continue

                    # Lazy-load sleep data
                    if is_sleep and not getattr(target_obj, "resultsNN_phase", None):
                        try:
                            target_obj.load_data(redo=redo)
                        except Exception as e:
                            warn(f"Could not load sleep data for {idx}: {e}")
                            continue

                    # Load Ripples
                    target_ripples = getattr(target_obj, "ripples", None)
                    if (
                        target_ripples is None and hasattr(target_obj, "load_ripples")
                    ) or redo:
                        try:
                            target_obj.load_ripples(redo=redo)
                            target_ripples = getattr(target_obj, "ripples", None)
                        except Exception as e:
                            warn(f"Skipping ripples for {idx}: {e}")
                            continue

                    if not target_ripples or "times" not in target_ripples:
                        continue

                    rip_times = target_ripples["times"]
                    rip_ts = Ts(t=rip_times)

                    try:
                        lfp = mouse_res.DataHelper.get_lfp_data(
                            channel_type="ripple",
                            network_path=getattr(mouse_res, "network_path", None),
                        )
                    except Exception as e:
                        warn(f"Could not load LFP for {idx}: {e}")
                        lfp = None

                    # Extract Time and Metric
                    try:
                        if is_sleep or row is None:
                            phase_dict = target_obj.resultsNN_phase.get(
                                suff
                            ) or target_obj.resultsNN_phase.get(phase, {})
                            sess_times = np.array(
                                phase_dict["times"][win_idx]
                            ).flatten()
                            pred_loss = np.array(
                                phase_dict.get(metric, phase_dict.get("predLoss"))[
                                    win_idx
                                ]
                            ).flatten()
                        else:
                            sess_times = np.array(row["timeNN"]).flatten()
                            pred_loss = np.array(row[metric]).flatten()
                    except (KeyError, IndexError, TypeError, AttributeError):
                        continue

                    sess_times = sess_times.astype(np.float64)
                    pred_loss = pred_loss.astype(np.float64)

                    if (
                        len(sess_times) == 0
                        or len(pred_loss) == 0
                        or np.isnan(pred_loss).all()
                    ):
                        continue

                    # Apply Z-score Renorm
                    if renorm:
                        try:
                            loss_mean = np.nanmean(pred_loss)
                            loss_std = np.nanstd(pred_loss)
                            if loss_std > 0:
                                pred_loss = (pred_loss - loss_mean) / loss_std
                        except Exception as e:
                            warn(f"Renormalization failed for {idx}: {e}")
                            continue

                    phase_clean = phase.strip("_").lower()
                    valid_epochs = getattr(mouse_res, phase_clean, None)
                    if valid_epochs is None:
                        valid_epochs = IntervalSet(
                            start=[sess_times[0]],
                            end=[sess_times[-1]],
                        )

                    try:
                        # Fetch stim epochs with a 500ms buffer on both sides
                        stim_epochs = mouse_res.DataHelper.get_stim_epochs(
                            before=0.5, after=0.5
                        )
                        if stim_epochs is not None and len(stim_epochs) > 0:
                            valid_epochs = valid_epochs.set_diff(
                                stim_epochs
                            ).drop_short_intervals(0.001)
                    except Exception:
                        pass

                    mouse_peth = compute_gap_protected_peth(
                        sess_times=sess_times,
                        pred_loss=pred_loss,
                        rip_times=rip_ts.restrict(valid_epochs).times(),
                        window_size=window,
                        valid_epochs=valid_epochs,
                    )

                    if mouse_peth is not None and mouse_peth.shape[1] > 0:
                        pooled_peth_dict[suff][win_idx].append(mouse_peth)

                    if lfp is not None:
                        curr_lfp = lfp.as_tsd().restrict(valid_epochs)
                        if renorm:
                            try:
                                # apply z score norm with baseline values (ie no stim)
                                lfp_mean = np.nanmean(curr_lfp.values)
                                lfp_std = np.nanstd(curr_lfp.values)
                                if lfp_std > 0:
                                    curr_lfp = (curr_lfp - lfp_mean) / lfp_std
                            except Exception as e:
                                warn(f"Renormalization failed for {idx}: {e}")
                                continue

                        mouse_lfp_peth = compute_perievent(
                            data=curr_lfp,
                            events=rip_ts.restrict(valid_epochs),
                            window=(win_min, win_max),
                        )
                        if hasattr(lfp, "unload"):
                            lfp.unload()
                        if mouse_lfp_peth is not None and mouse_lfp_peth.shape[1] > 0:
                            pooled_lfp_dict[suff][win_idx].append(mouse_lfp_peth)

        # 5. Concatenate PETHs across all mice onto a Universal Time Grid
        final_peth_dict = {suff: [] for suff in formatted_suffixes}
        final_lfp_dict = {suff: [] for suff in formatted_suffixes}

        for suff in formatted_suffixes:
            for i in range(len(time_windows)):
                # --- PROCESS LOSS PETH ---
                peth_list = pooled_peth_dict[suff][i]
                if not peth_list:
                    final_peth_dict[suff].append(None)
                else:
                    # 1. Define the Universal Time Axis from the first valid mouse
                    common_time = peth_list[0].index.values
                    standardized_dfs = []

                    # 2. Interpolate all subsequent PETHs onto the Universal Axis
                    for p in peth_list:
                        df_p = p.as_dataframe()
                        combined_index = np.union1d(df_p.index.values, common_time)
                        # Reindex to combine both, linearly interpolate the gaps, then extract exactly the common_time
                        df_aligned = (
                            df_p.reindex(combined_index)
                            .interpolate(method="index")
                            .reindex(common_time)
                        )
                        standardized_dfs.append(df_aligned)

                    concatenated_df = pd.concat(standardized_dfs, axis=1)
                    concatenated_df.columns = range(concatenated_df.shape[1])
                    merged_peth = TsdFrame(
                        t=concatenated_df.index.values, d=concatenated_df.values
                    )
                    final_peth_dict[suff].append(merged_peth)

                # --- PROCESS LFP PETH ---
                lfp_list = pooled_lfp_dict[suff][i]
                if not lfp_list:
                    final_lfp_dict[suff].append(None)
                else:
                    # LFP runs at high sampling rate, so it gets its own Universal Axis
                    common_time_lfp = lfp_list[0].index.values
                    standardized_lfp_dfs = []

                    for lfp_peth in lfp_list:
                        df_l = lfp_peth.as_dataframe()
                        combined_index = np.union1d(df_l.index.values, common_time_lfp)
                        df_aligned = (
                            df_l.reindex(combined_index)
                            .interpolate(method="index")
                            .reindex(common_time_lfp)
                        )
                        standardized_lfp_dfs.append(df_aligned)

                    concatenated_lfp = pd.concat(standardized_lfp_dfs, axis=1)
                    concatenated_lfp.columns = range(concatenated_lfp.shape[1])
                    merged_lfp = TsdFrame(
                        t=concatenated_lfp.index.values, d=concatenated_lfp.values
                    )
                    final_lfp_dict[suff].append(merged_lfp)

        # 6. Plot
        ripple_analysis_utils.plot_peth_losspredict(
            peth_dict=final_peth_dict,
            time_windows=time_windows,
            epoch_labels=formatted_suffixes,
            folder_figures=folder if save else None,
            window_size=window,
            filename_prefix=f"cohort_lossWakeRipples_PETH_{metric}{'_renorm' if renorm else ''}",
            metric=metric,
            lfp_peth_dict=final_lfp_dict,
        )

        return final_peth_dict, final_lfp_dict, time_windows, formatted_suffixes

    def compare_ann_vs_bayes(
        self,
        phases: Optional[List[str]] = None,
        winMS: Optional[Union[int, List[int]]] = None,
        agg_func: Literal["median", "mean"] = "median",
        use_mov_epochs: bool = True,
        outlier_iqr_mult: float = 1.5,
        remove_outliers: bool = False,
        label_outliers: bool = True,
        chance_eucl: Optional[float] = None,
        chance_lin: Optional[float] = None,
        show_chance: bool = True,
        plot: bool = True,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compare ANN vs. Bayesian decoding accuracy (2D Euclidean & 1D Linear errors)
        across phases during active movement (`mov` epochs), with optional outlier
        removal, chance-level reference lines, paired statistical tests, and outlier labeling.
        """

        if (
            not hasattr(self, "results_df")
            or self.results_df is None
            or self.results_df.empty
        ):
            raise ValueError(
                "results_df is empty. Run convert_to_df() or retrain_bayes_all_mice() first."
            )

        df = self.results_df.reset_index().copy()
        mouse_col = "mouse_name" if "mouse_name" in df.columns else "mouse"
        bayes_2d_col = "bayesPred"

        required = [
            mouse_col,
            "phase",
            "winMS",
            "featurePred",
            "featureTrue",
            bayes_2d_col,
            "linearPred",
            "linearTrue",
            "bayesLinPred",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in results_df: {missing}")

        df["phase_clean"] = df["phase"].astype(str).str.lstrip("_")

        if phases is not None:
            target_phases = [str(p).lstrip("_") for p in phases]
            df = df[df["phase_clean"].isin(target_phases)]
        else:
            canonical_order = ["training", "pre", "cond", "post", "extinction"]
            present = df["phase_clean"].unique().tolist()
            target_phases = [p for p in canonical_order if p in present] + [
                p
                for p in present
                if p not in canonical_order and "sleep" not in p.lower()
            ]
            df = df[df["phase_clean"].isin(target_phases)]

        if winMS is not None:
            win_list = (
                [int(winMS)]
                if isinstance(winMS, (int, np.integer))
                else [int(w) for w in winMS]
            )
            df = df[df["winMS"].astype(int).isin(win_list)]

        reducer = np.nanmedian if agg_func == "median" else np.nanmean
        per_mouse_rows = []

        for _, row in df.iterrows():
            times = (
                np.asarray(row["timeNN"]).reshape(-1)
                if "timeNN" in row and row["timeNN"] is not None
                else np.array([])
            )
            ann_xy_raw = np.asarray(row["featurePred"], dtype=np.float64)
            bayes_xy_raw = np.asarray(row[bayes_2d_col], dtype=np.float64)
            true_xy_raw = np.asarray(row["featureTrue"], dtype=np.float64)
            ann_lin = np.asarray(row["linearPred"], dtype=np.float64).reshape(-1)
            bayes_lin = np.asarray(row["bayesLinPred"], dtype=np.float64).reshape(-1)
            true_lin = np.asarray(row["linearTrue"], dtype=np.float64).reshape(-1)

            if ann_xy_raw.ndim < 2 or bayes_xy_raw.ndim < 2 or true_xy_raw.ndim < 2:
                continue
            if (
                ann_xy_raw.shape[1] < 2
                or bayes_xy_raw.shape[1] < 2
                or true_xy_raw.shape[1] < 2
            ):
                continue

            n_frames = min(
                len(ann_xy_raw),
                len(bayes_xy_raw),
                len(true_xy_raw),
                len(ann_lin),
                len(bayes_lin),
                len(true_lin),
                len(times) if len(times) > 0 else len(ann_lin),
            )
            if n_frames == 0:
                continue

            ann_xy = ann_xy_raw[:n_frames, :2] * EC
            bayes_xy = bayes_xy_raw[:n_frames, :2] * EC
            true_xy = true_xy_raw[:n_frames, :2] * EC
            ann_lin = ann_lin[:n_frames]
            bayes_lin = bayes_lin[:n_frames]
            true_lin = true_lin[:n_frames]
            times_sub = (
                times[:n_frames]
                if len(times) >= n_frames
                else np.arange(n_frames, dtype=float)
            )

            mov_mask = None
            if (
                use_mov_epochs
                and callable(inEpochsMask)
                and "results" in row
                and row["results"] is not None
            ):
                res_obj = row["results"]
                dh = getattr(
                    res_obj, "DataHelper", getattr(res_obj, "data_helper", None)
                )
                if dh is not None:
                    try:
                        if not hasattr(dh, "mov_epochs") or dh.mov_epochs is None:
                            dh.get_mov_epochs()
                        mov_mask = (
                            inEpochsMask(times_sub, dh.mov_epochs)
                            .astype(bool)
                            .reshape(-1)
                        )
                    except Exception:
                        mov_mask = None

            if mov_mask is None or len(mov_mask) != n_frames:
                if "speedMask" in row and row["speedMask"] is not None:
                    sm = np.asarray(row["speedMask"], dtype=bool).reshape(-1)
                    mov_mask = (
                        sm[:n_frames]
                        if len(sm) >= n_frames
                        else np.ones(n_frames, dtype=bool)
                    )
                else:
                    mov_mask = np.ones(n_frames, dtype=bool)

            valid = (
                mov_mask
                & (~np.isnan(ann_xy).any(axis=1))
                & (~np.isnan(bayes_xy).any(axis=1))
                & (~np.isnan(true_xy).any(axis=1))
                & (~np.isnan(ann_lin))
                & (~np.isnan(bayes_lin))
                & (~np.isnan(true_lin))
            )
            if not np.any(valid):
                continue

            ann_eucl_err = np.linalg.norm(ann_xy[valid] - true_xy[valid], axis=1)
            bayes_eucl_err = np.linalg.norm(bayes_xy[valid] - true_xy[valid], axis=1)
            ann_lin_err = np.abs(ann_lin[valid] - true_lin[valid])
            bayes_lin_err = np.abs(bayes_lin[valid] - true_lin[valid])

            mouse_id = (
                f"{row[mouse_col]}_{row['manipe']}"
                if "manipe" in row and pd.notna(row["manipe"])
                else str(row[mouse_col])
            )

            per_mouse_rows.append(
                {
                    "mouse_id": mouse_id,
                    "mouse_name": str(row[mouse_col]),
                    "manipe": str(row["manipe"])
                    if "manipe" in row and pd.notna(row["manipe"])
                    else "",
                    "phase": row["phase_clean"],
                    "winMS": int(row["winMS"]),
                    "n_mov_frames": int(np.sum(valid)),
                    "ann_eucl": float(reducer(ann_eucl_err)),
                    "bayes_eucl": float(reducer(bayes_eucl_err)),
                    "ann_lin": float(reducer(ann_lin_err)),
                    "bayes_lin": float(reducer(bayes_lin_err)),
                }
            )

        per_mouse_df = pd.DataFrame(per_mouse_rows)
        if per_mouse_df.empty:
            raise ValueError(
                "No valid movement frames found across selected phases/windows."
            )

        per_mouse_df = per_mouse_df.groupby(
            ["mouse_id", "mouse_name", "manipe", "phase", "winMS"], as_index=False
        ).agg(
            {
                "n_mov_frames": "sum",
                "ann_eucl": "mean",
                "bayes_eucl": "mean",
                "ann_lin": "mean",
                "bayes_lin": "mean",
            }
        )

        # Tukey upper-fence outlier detection (Q3 + outlier_iqr_mult * IQR)
        def _flag_outliers(vals: np.ndarray) -> np.ndarray:
            if len(vals) < 4:
                return np.zeros(len(vals), dtype=bool)
            q25, q75 = np.percentile(vals, [25, 75])
            iqr = q75 - q25
            if iqr <= 1e-12:
                return np.zeros(len(vals), dtype=bool)
            return vals > (q75 + outlier_iqr_mult * iqr)

        def _holm_bonferroni(p_vals: List[float]) -> List[float]:
            m = len(p_vals)
            if m == 0:
                return []
            order = np.argsort(p_vals)
            adjusted = np.empty(m, dtype=np.float64)
            running_max = 0.0
            for rank, idx in enumerate(order):
                p_adj = min(1.0, p_vals[idx] * (m - rank))
                running_max = max(running_max, p_adj)
                adjusted[idx] = running_max
            return adjusted.tolist()

        def _p_to_stars(p: float) -> str:
            if np.isnan(p):
                return "n/a"
            if p < 1e-4:
                return "****"
            if p < 1e-3:
                return "***"
            if p < 1e-2:
                return "**"
            if p < 0.05:
                return "*"
            return "ns"

        stats_rows = []
        outlier_records = []
        filtered_mouse_frames = []

        for w_val, w_grp in per_mouse_df.groupby("winMS", sort=True):
            phase_order = [p for p in target_phases if p in w_grp["phase"].unique()]
            for ph in phase_order:
                sub = (
                    w_grp[w_grp["phase"] == ph]
                    .dropna(subset=["ann_eucl", "bayes_eucl", "ann_lin", "bayes_lin"])
                    .reset_index(drop=True)
                )
                if len(sub) < 2:
                    continue

                out_mask_any = np.zeros(len(sub), dtype=bool)

                for metric_key, metric_label in [
                    ("eucl", "Euclidean_2D"),
                    ("lin", "Linear_1D"),
                ]:
                    a_raw = sub[f"ann_{metric_key}"].to_numpy()
                    b_raw = sub[f"bayes_{metric_key}"].to_numpy()
                    diff_raw = b_raw - a_raw

                    out_ann = _flag_outliers(a_raw)
                    out_bay = _flag_outliers(b_raw)
                    out_diff = _flag_outliers(np.abs(diff_raw))
                    any_out = out_ann | out_bay | out_diff
                    out_mask_any |= any_out

                    for idx_o in np.where(any_out)[0]:
                        reasons = []
                        if out_ann[idx_o]:
                            reasons.append("ANN_high_err")
                        if out_bay[idx_o]:
                            reasons.append("Bayes_high_err")
                        if out_diff[idx_o]:
                            reasons.append("Large_delta")
                        outlier_records.append(
                            {
                                "winMS": int(w_val),
                                "phase": ph,
                                "metric": metric_label,
                                "mouse_name": sub.loc[idx_o, "mouse_name"],
                                "manipe": sub.loc[idx_o, "manipe"],
                                "ANN_err": round(float(a_raw[idx_o]), 4),
                                "Bayes_err": round(float(b_raw[idx_o]), 4),
                                "Bayes_minus_ANN": round(float(diff_raw[idx_o]), 4),
                                "reason": "+".join(reasons),
                            }
                        )

                    keep_idx = (
                        ~any_out if remove_outliers else np.ones(len(sub), dtype=bool)
                    )
                    if np.sum(keep_idx) < 2:
                        keep_idx = np.ones(len(sub), dtype=bool)

                    a = a_raw[keep_idx]
                    b = b_raw[keep_idx]
                    diff = b - a

                    ann_out_names = sub.loc[out_ann, "mouse_name"].tolist()
                    bay_out_names = sub.loc[out_bay, "mouse_name"].tolist()

                    try:
                        w_stat, w_pval = stats.wilcoxon(a, b, zero_method="wilcox")
                    except ValueError:
                        w_stat, w_pval = np.nan, 1.0

                    t_stat, t_pval = stats.ttest_rel(a, b)
                    sd_diff = float(np.std(diff, ddof=1))
                    cohen_dz = float(np.mean(diff) / sd_diff) if sd_diff > 0 else np.nan
                    win_rate = float(np.mean(a < b))

                    chance_ref = chance_eucl if metric_key == "eucl" else chance_lin
                    ann_below_chance_frac = (
                        float(np.mean(a < chance_ref))
                        if chance_ref is not None
                        else np.nan
                    )
                    bayes_below_chance_frac = (
                        float(np.mean(b < chance_ref))
                        if chance_ref is not None
                        else np.nan
                    )

                    stats_rows.append(
                        {
                            "winMS": int(w_val),
                            "phase": ph,
                            "metric": metric_label,
                            "n_mice": int(len(a)),
                            "n_removed_outliers": int(np.sum(keep_idx == False))
                            if remove_outliers
                            else 0,
                            f"ANN_{agg_func}_of_mice": float(reducer(a)),
                            "ANN_IQR": float(
                                np.percentile(a, 75) - np.percentile(a, 25)
                            ),
                            f"Bayes_{agg_func}_of_mice": float(reducer(b)),
                            "Bayes_IQR": float(
                                np.percentile(b, 75) - np.percentile(b, 25)
                            ),
                            "ANN_mean": float(np.mean(a)),
                            "ANN_sem": float(stats.sem(a)) if len(a) > 1 else np.nan,
                            "Bayes_mean": float(np.mean(b)),
                            "Bayes_sem": float(stats.sem(b)) if len(b) > 1 else np.nan,
                            "median_diff_Bayes_minus_ANN": float(np.median(diff)),
                            "ANN_beats_Bayes_frac": win_rate,
                            "chance_level": float(chance_ref)
                            if chance_ref is not None
                            else np.nan,
                            "ANN_better_than_chance_frac": ann_below_chance_frac,
                            "Bayes_better_than_chance_frac": bayes_below_chance_frac,
                            "cohen_dz": cohen_dz,
                            "wilcoxon_stat": float(w_stat)
                            if np.isfinite(w_stat)
                            else np.nan,
                            "wilcoxon_p": float(w_pval),
                            "ttest_stat": float(t_stat)
                            if np.isfinite(t_stat)
                            else np.nan,
                            "ttest_p": float(t_pval),
                            "ANN_outliers": ", ".join(ann_out_names)
                            if ann_out_names
                            else "-",
                            "Bayes_outliers": ", ".join(bay_out_names)
                            if bay_out_names
                            else "-",
                        }
                    )

                sub_plot = (
                    sub[~out_mask_any].reset_index(drop=True)
                    if (remove_outliers and np.sum(~out_mask_any) >= 2)
                    else sub.copy()
                )
                filtered_mouse_frames.append(sub_plot)

        stats_df = pd.DataFrame(stats_rows)
        if not stats_df.empty:
            stats_df["wilcoxon_p_holm"] = np.nan
            stats_df["ttest_p_holm"] = np.nan
            for (_, _), idx in stats_df.groupby(["winMS", "metric"]).groups.items():
                stats_df.loc[idx, "wilcoxon_p_holm"] = _holm_bonferroni(
                    stats_df.loc[idx, "wilcoxon_p"].tolist()
                )
                stats_df.loc[idx, "ttest_p_holm"] = _holm_bonferroni(
                    stats_df.loc[idx, "ttest_p"].tolist()
                )
            stats_df["sig"] = stats_df["wilcoxon_p_holm"].apply(_p_to_stars)

        if outlier_records:
            mode_tag = "REMOVED" if remove_outliers else "FLAGGED ONLY"
            print(f"=== DETECTED OUTLIER MICE ({mode_tag}, IQR rule) ===")
            print(pd.DataFrame(outlier_records).to_string(index=False))

        plot_df = (
            pd.concat(filtered_mouse_frames, ignore_index=True)
            if filtered_mouse_frames
            else per_mouse_df
        )

        # 5. Paired Visualization with Chance Line & Optional Outlier Annotations
        if plot and not stats_df.empty:
            for w_val, w_grp in plot_df.groupby("winMS", sort=True):
                phase_order = [p for p in target_phases if p in w_grp["phase"].unique()]
                fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.0), dpi=150)

                for ax, (metric_key, metric_label, ylabel, c_val) in zip(
                    axes,
                    [
                        (
                            "eucl",
                            "Euclidean_2D",
                            f"{agg_func.capitalize()} 2D Euclidean Error (cm)",
                            chance_eucl,
                        ),
                        (
                            "lin",
                            "Linear_1D",
                            f"{agg_func.capitalize()} 1D Linear Error",
                            chance_lin,
                        ),
                    ],
                ):
                    x_positions = np.arange(len(phase_order))
                    offset = 0.16

                    for i, ph in enumerate(phase_order):
                        sub = (
                            w_grp[w_grp["phase"] == ph]
                            .dropna(subset=[f"ann_{metric_key}", f"bayes_{metric_key}"])
                            .reset_index(drop=True)
                        )
                        a = sub[f"ann_{metric_key}"].to_numpy()
                        b = sub[f"bayes_{metric_key}"].to_numpy()
                        m_names = sub["mouse_name"].astype(str).tolist()

                        out_ann = _flag_outliers(a)
                        out_bay = _flag_outliers(b)
                        out_diff = _flag_outliers(np.abs(b - a))

                        for idx_m, (ai, bi) in enumerate(zip(a, b)):
                            is_pair_out = (
                                out_ann[idx_m] or out_bay[idx_m] or out_diff[idx_m]
                            )
                            ax.plot(
                                [i - offset, i + offset],
                                [ai, bi],
                                color="#c0392b" if is_pair_out else "0.65",
                                alpha=0.85 if is_pair_out else 0.45,
                                lw=1.3 if is_pair_out else 0.9,
                                zorder=2 if is_pair_out else 1,
                            )

                        bp_ann = ax.boxplot(
                            a,
                            positions=[i - offset],
                            widths=0.22,
                            patch_artist=True,
                            showfliers=False,
                            zorder=2,
                        )
                        bp_bay = ax.boxplot(
                            b,
                            positions=[i + offset],
                            widths=0.22,
                            patch_artist=True,
                            showfliers=False,
                            zorder=2,
                        )
                        for patch in bp_ann["boxes"]:
                            patch.set_facecolor("#2b5c8f")
                            patch.set_alpha(0.75)
                        for patch in bp_bay["boxes"]:
                            patch.set_facecolor("#d95f02")
                            patch.set_alpha(0.75)
                        for med in bp_ann["medians"] + bp_bay["medians"]:
                            med.set_color("black")
                            med.set_linewidth(1.5)

                        ax.scatter(
                            np.full_like(a, i - offset),
                            a,
                            color="#2b5c8f",
                            s=np.where(out_ann, 34, 18),
                            edgecolor=np.where(out_ann, "black", "none"),
                            lw=0.8,
                            alpha=0.9,
                            zorder=3,
                            label="ANN" if i == 0 else "",
                        )
                        ax.scatter(
                            np.full_like(b, i + offset),
                            b,
                            color="#d95f02",
                            s=np.where(out_bay, 34, 18),
                            edgecolor=np.where(out_bay, "black", "none"),
                            lw=0.8,
                            alpha=0.9,
                            zorder=3,
                            label="Bayes (Pynapple)" if i == 0 else "",
                        )

                        if label_outliers and not remove_outliers:
                            for idx_m in np.where(out_ann | out_diff)[0]:
                                ax.annotate(
                                    m_names[idx_m],
                                    xy=(i - offset, a[idx_m]),
                                    xytext=(-5, 2),
                                    textcoords="offset points",
                                    ha="right",
                                    va="bottom",
                                    fontsize=7.2,
                                    fontweight="bold",
                                    color="#1b3b5c",
                                )
                            for idx_m in np.where(out_bay | out_diff)[0]:
                                ax.annotate(
                                    m_names[idx_m],
                                    xy=(i + offset, b[idx_m]),
                                    xytext=(5, 2),
                                    textcoords="offset points",
                                    ha="left",
                                    va="bottom",
                                    fontsize=7.2,
                                    fontweight="bold",
                                    color="#8c3b00",
                                )

                        row_stat = stats_df[
                            (stats_df["winMS"] == w_val)
                            & (stats_df["phase"] == ph)
                            & (stats_df["metric"] == metric_label)
                        ]
                        if not row_stat.empty:
                            sig_str = row_stat["sig"].iloc[0]
                            p_val_h = row_stat["wilcoxon_p_holm"].iloc[0]
                            y_top = max(np.max(a), np.max(b)) * 1.08
                            h_bar = y_top * 0.03
                            ax.plot(
                                [i - offset, i - offset, i + offset, i + offset],
                                [y_top, y_top + h_bar, y_top + h_bar, y_top],
                                lw=1.1,
                                color="black",
                            )
                            ax.text(
                                i,
                                y_top + h_bar * 1.15,
                                f"{sig_str}\n(p={p_val_h:.2g})",
                                ha="center",
                                va="bottom",
                                fontsize=8.5,
                            )

                    if show_chance and c_val is not None and np.isfinite(c_val):
                        ax.axhline(
                            float(c_val),
                            color="#444444",
                            ls="--",
                            lw=1.3,
                            zorder=1,
                            label=f"Chance ({float(c_val):.2f})",
                        )

                    ax.set_xticks(x_positions)
                    ax.set_xticklabels(phase_order, fontsize=11)
                    ax.set_ylabel(ylabel, fontsize=10.5)
                    ax.set_title(
                        f"{metric_label.replace('_', ' ')} (mov epochs)", fontsize=12
                    )
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.16)
                    if metric_key == "eucl":
                        ax.legend(frameon=False, loc="upper left")

                out_suffix = " [outliers removed]" if remove_outliers else ""
                fig.suptitle(
                    f"ANN vs. Pynapple Bayesian Decoding — Window {w_val} ms (N={w_grp['mouse_id'].nunique()} mice){out_suffix}",
                    fontsize=13,
                    fontweight="bold",
                )
                fig.tight_layout()
                if save_path is not None:
                    base, ext = os.path.splitext(save_path)
                    out_file = f"{base}_{w_val}ms{ext or '.png'}"
                    fig.savefig(out_file, dpi=200)
                if show:
                    plt.show()
                else:
                    plt.close(fig)

        return stats_df, per_mouse_df


def split_mouse_manipe(s_key):
    try:
        mouse_name, group_label = s_key.split("_")
    except ValueError:
        mouse_name, expindex, group_label = s_key.split("_")
        mouse_name = f"{mouse_name}_{expindex}"

    return mouse_name, group_label


def _compute_2d_spatial_reactivation(
    rs_tsd, pos_x, pos_y, pos_t, epoch_interval, bins=10
):
    """Helper to bin reactivation strength onto a 2D spatial maze grid."""
    rs_restricted = rs_tsd.restrict(epoch_interval)
    if len(rs_restricted) == 0:
        return np.zeros((bins, bins))

    rs_times = rs_restricted.times()
    rs_vals = rs_restricted.values

    # Interpolate x, y positions to match reactivation time bins
    interp_x = np.interp(rs_times, pos_t, pos_x)
    interp_y = np.interp(rs_times, pos_t, pos_y)

    x_edges = np.linspace(0, 1, bins + 1)
    y_edges = np.linspace(0, 1, bins + 1)

    grid = np.zeros((bins, bins))
    for i in range(bins):
        for j in range(bins):
            mask = (
                (interp_x >= x_edges[i])
                & (interp_x < x_edges[i + 1])
                & (interp_y >= y_edges[j])
                & (interp_y < y_edges[j + 1])
            )
            if np.any(mask):
                grid[i, j] = np.nanmean(rs_vals[mask])
            else:
                grid[i, j] = np.nan
    return grid


def _init_worker_plotter(cls_ref, winMS, kwargs_dict):
    """
    Initialize the worker plotter for rendering frames.
    This is used to set up the plotter in a multiprocessing context.
    """
    import matplotlib

    matplotlib.use("Agg")  # Use a non-interactive backend for rendering
    global _plotter_instance
    _plotter_instance = cls_ref.init_plotter(winMS, **kwargs_dict)
    return _plotter_instance


def _render_frame_worker(i, **kwargs):
    """
    Worker function to render a single frame in parallel.
    This is used by joblib to render frames in parallel.
    """
    global _plotter_instance
    save_path = os.path.join(_plotter_instance.output_dir, f"frame_{i:04d}.png")
    _plotter_instance.animate_frame(i, save_path=save_path, **kwargs)


def get_1d_tuning_curve(positions, mask_indices, bins=50, sigma=1.5):
    """
    Generates a smoothed 1D density curve.
    Returns: (density_values, bin_centers)
    """
    # Filter data by mask (e.g., is_freeze)
    masked_data = positions[mask_indices]

    # Calculate histogram
    counts, bin_edges = np.histogram(masked_data, bins=bins, range=(0, 1))

    # Smooth the curve
    density = gaussian_filter1d(counts.astype(float), sigma=sigma)

    # Optional: Normalize to unit area or max (unit area is better for probability)
    if np.sum(density) > 0:
        density /= np.sum(density)

    # Calculate bin centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return density, bin_centers


def _process_row_dict(row: Dict[str, Any]) -> Dict[str, Any]:
    """Pure worker function executed across CPU cores via joblib."""
    res = {}

    feat_pred = row.get("featurePred")
    feat_true = row.get("featureTrue")
    lin_pred = row.get("linearPred")
    lin_true = row.get("linearTrue")
    pred_loss = row.get("predLoss")
    results_obj = row.get("results")
    data_helper = getattr(results_obj, "data_helper", None)

    has_pred = feat_pred is not None and feat_true is not None
    has_lin = lin_pred is not None and lin_true is not None
    has_loss = pred_loss is not None

    # 1. Base Errors
    if has_pred:
        errors = np.linalg.norm(feat_pred - feat_true, axis=1).astype(np.float32)
        res["error"] = errors
        res["mean_error"] = (
            np.nanmean(errors, dtype=np.float32) * np.ones_like(errors)
        ).astype(np.float32)

    if has_lin:
        lin_errors = np.abs(lin_pred - lin_true).astype(np.float32)
        res["lin_error"] = lin_errors
        res["mean_lin_error"] = (
            np.nanmean(lin_errors, dtype=np.float32) * np.ones_like(lin_errors)
        ).astype(np.float32)

    # 2. Selected Metrics (Lowest 20% loss window evaluation)
    if has_loss:
        threshold = np.quantile(pred_loss, 0.2).astype(np.float32)
        res["predLossThreshold"] = (threshold * np.ones_like(pred_loss)).astype(
            np.float32
        )
        mask = (pred_loss <= threshold).astype(
            bool
        )  # WARNING: we might need to change this to >= depending on how the threshold is defined

        if has_pred:
            errors_selected = copy.deepcopy(errors)
            errors_selected[~mask] = np.nan
            res["error_selected"] = errors_selected
            res["mean_error_selected"] = (
                np.nanmean(errors_selected, dtype=np.float32)
                * np.ones_like(errors_selected)
            ).astype(np.float32)

            if results_obj is not None and hasattr(
                results_obj, "get_training_imbalance"
            ):
                imb_val = results_obj.get_training_imbalance(positions=feat_pred[mask])
                res["asymmetry_index_on_selected_predicted"] = (
                    np.array(imb_val, dtype=np.float32) * np.ones_like(errors_selected)
                ).astype(np.float32)

        if has_lin:
            lin_errors_select = copy.deepcopy(lin_errors)
            lin_errors_select[~mask] = np.nan
            res["lin_error_selected"] = lin_errors_select
            res["mean_lin_error_selected"] = (
                np.nanmean(lin_errors_select, dtype=np.float32)
                * np.ones_like(lin_errors_select)
            ).astype(np.float32)

    # 3. Indices and Directions
    if (
        has_pred
        and results_obj is not None
        and hasattr(results_obj, "get_training_imbalance")
    ):
        imb_val = results_obj.get_training_imbalance(positions=feat_pred)
        res["asymmetry_index_on_predicted"] = (
            np.array(imb_val, dtype=np.float32)
            * np.ones(feat_pred.shape[0], dtype=np.float32)
        ).astype(np.float32)

    if (
        has_lin
        and data_helper is not None
        and hasattr(data_helper, "_get_traveling_direction")
    ):
        true_dir = data_helper._get_traveling_direction(lin_true)
        pred_dir = data_helper._get_traveling_direction(lin_pred)

        res["true_binary_direction"] = (
            np.array(true_dir, dtype=np.float32) * np.ones_like(lin_true)
        ).astype(np.float32)
        res["predicted_binary_direction"] = (
            np.array(pred_dir, dtype=np.float32) * np.ones_like(lin_pred)
        ).astype(np.float32)

    return res


def _divide_array_series(num_list, denom_list):
    """Fast list comprehension for element-wise array division (10x faster than apply)."""
    res = []
    for num, denom in zip(num_list, denom_list):
        if isinstance(num, np.ndarray) and isinstance(denom, np.ndarray):
            safe_denom = np.where(denom == 0, np.nan, denom)
            res.append(num / safe_denom)
        else:
            res.append(np.nan)
    return res


def _process_single_mouse(
    mouse_nb: int,
    manipe: str,
    mouse_full_name: str,
    exp_index: Optional[int],
    Dir: pd.DataFrame,
    nameExp: str,
    suffixes: List[str],
    phases: List[str],
    timeWindows: List[int],
    template_phase: str,
    redo: bool,
    disable: bool,
    **kwargs,
) -> List[pd.DataFrame]:
    """Worker function executed in parallel for a single mouse across CPU cores.

    Safely handles cases where convert_to_df() returns None or an empty DataFrame.
    """
    mouse_dfs = []
    str_mouse_nb = str(mouse_nb)
    if exp_index is not None and exp_index != 0:
        # look if last part of manipe & mouse_full_name is a digit (exp index) and remove it if it matches the current exp_index
        if mouse_full_name[-1] == str(exp_index):
            mouse_full_name = mouse_full_name[: -len(str(exp_index))].rstrip("_")
            manipe = manipe[: -len(str(exp_index))].rstrip("_")

    mouse_full_name_exp = (
        f"{mouse_full_name}_exp{exp_index}"
        if exp_index is not None and exp_index != 0
        else mouse_full_name
    )

    for suffix, phase in zip(suffixes, phases):
        if phase in ["training", "full_pre"]:
            continue

        add_training = phase == template_phase
        add_full_pre = phase == template_phase

        # 1. Instantiate the lazy proxy for this specific session
        proxy = LazyMouseResult(
            Dir=Dir,
            mouse_name=str_mouse_nb,
            manipe=manipe,
            nameExp=nameExp,
            phase=suffix.strip("_"),
            suffix=suffix,
            exp_index=exp_index,
            windows=timeWindows if isinstance(timeWindows, list) else [timeWindows],
            add_training=add_training,
            add_full_pre=add_full_pre,
            **kwargs,
        )

        # 2. Safely resolve Mouse_Results and extract the data DataFrame
        try:
            mouse_res_obj = proxy._resolve()

            # Guard against None returned by proxy resolution or missing data
            if mouse_res_obj is None:
                continue

            # Call convert_to_df with disable=True so inner loops don't spam progress bars
            sub_df = mouse_res_obj.convert_to_df(redo=redo, disable=True)

        except (FileNotFoundError, KeyError, ValueError, AttributeError) as e:
            # Catch file/parsing errors per session so one missing file doesn't crash the whole worker pool
            print(f"⚠️ [Skipping] {mouse_full_name_exp} ({phase}): {e}")
            continue
        except Exception as e:
            print(
                f"❌ [Error] Unexpected error processing {mouse_full_name_exp} ({phase}): {e}"
            )
            continue

        # 3. Explicit check for None or empty DataFrame
        if sub_df is None or not isinstance(sub_df, pd.DataFrame) or sub_df.empty:
            continue

        # Reset index if it came back MultiIndexed from single-mouse conversion
        sub_df = sub_df.reset_index()

        # 4. Attach top-level metadata & LazyMouseResult proxy directly to row cells
        sub_df["nameExp"] = nameExp
        sub_df["mouse_name"] = mouse_full_name_exp
        sub_df["results"] = proxy

        mouse_dfs.append(sub_df)

    return mouse_dfs


def compute_benchenane_rate(rs_tsd, epoch, threshold):
    if epoch is None or len(epoch) == 0:
        return np.nan
    restricted = rs_tsd.restrict(epoch)
    vals = restricted.values
    if len(vals) < 3:
        return np.nan
    dt = np.median(np.diff(restricted.times()))
    min_distance = max(1, int(0.1 / dt))
    peaks, _ = find_peaks(vals, height=threshold, distance=min_distance)
    tot_time_sec = np.sum([en - st for st, en in zip(epoch.start, epoch.end)])
    return len(peaks) / tot_time_sec if tot_time_sec > 0 else np.nan


def compute_rs_feature(
    rs_tsd,
    epoch,
    rs_metric,
    threshold_val=None,
    threshold_sd=DEFAULT_THRESHOLD_SD,
    baseline_tsd=None,
):
    if epoch is None or len(epoch) == 0:
        return np.nan
    vals = rs_tsd.restrict(epoch).values
    if len(vals) == 0:
        return np.nan

    if rs_metric == "rate":
        if threshold_val is not None:
            th = threshold_val
        else:
            base_vals = baseline_tsd.values if baseline_tsd is not None else vals
            th = np.nanmean(base_vals) + threshold_sd * np.nanstd(base_vals)
        return compute_benchenane_rate(rs_tsd, epoch, threshold=th)
    elif rs_metric == "mean":
        return float(np.mean(vals))
    elif rs_metric == "median":
        return float(np.median(vals))
    elif rs_metric == "max":
        return float(np.max(vals))
    else:
        raise ValueError(
            f"Unknown rs metric {rs_metric}. Was expecting one of 'rate', 'mean', 'median', 'max'."
        )


def compute_and_plot_spatial_map(
    rs_target, pos_tsd, target_ep, ax, benchenane_th, n_bins_2d, allowed_mask
):
    """Helper function to compute and plot the spatial rate map for a given assembly."""
    if len(rs_target) > 0:
        dt = np.median(np.diff(rs_target.times()))
        min_distance = max(1, int(0.1 / dt))
        peak_idxs, _ = find_peaks(
            rs_target.values, height=benchenane_th, distance=min_distance
        )

        if len(peak_idxs) > 5:
            peak_times = rs_target.times()[peak_idxs]
            rs_events = TsGroup({0: Ts(t=peak_times)})

            tc_2d = compute_tuning_curves(
                data=rs_events,
                features=pos_tsd,
                epochs=target_ep,
                bins=n_bins_2d,
                range=[(0, 1), (0, 1)],
            )
            smoothed = np.empty_like(tc_2d.values)
            for i in range(tc_2d.values.shape[0]):
                smoothed[i] = topological_smooth(tc_2d.values[i], allowed_mask.T, 5)
            tc_2d.values = smoothed
            assembly_rate_map = tc_2d.values[0].T
        else:
            assembly_rate_map = np.zeros((n_bins_2d, n_bins_2d))
    else:
        assembly_rate_map = np.zeros((n_bins_2d, n_bins_2d))

    assembly_rate_map[~allowed_mask] = np.nan
    ax.imshow(assembly_rate_map, origin="lower", extent=[0, 1, 0, 1], cmap="cmc.batlow")
    ax.set_xticks([])
    ax.set_yticks([])

    return assembly_rate_map


def get_assemblies(
    react_dict,
    ep_pre,
    ep_post,
    rs_metric,
    threshold_val=None,
    threshold_sd=DEFAULT_THRESHOLD_SD,
    sort_by="rs",
    min_members=5,
    force_members=None,
):
    """Evaluates assemblies and returns them sorted either by Delta RS ('rs') or PC Index ('variance')."""
    rs_templates = react_dict["rs"]
    all_weights = react_dict["eigenvectors"]
    assembly_scores = []

    for t_idx, rs_tsd in rs_templates.items():
        w = all_weights[:, t_idx].copy()
        if np.abs(np.min(w)) > np.max(w):
            w = -w

        n_cells = len(w)
        th_w = 1.0 / np.sqrt(max(n_cells, 1))

        valid_members = np.sum(w > th_w)
        if valid_members < min_members:
            if valid_members >= 3:
                pass  # Acceptable fallback
            else:
                continue  # Skip if fewer than 3 cells contribute

        metric_pre = compute_rs_feature(
            rs_tsd,
            ep_pre,
            rs_metric,
            threshold_val=threshold_val,
            threshold_sd=threshold_sd,
            baseline_tsd=rs_tsd.restrict(ep_pre),
        )
        metric_post = compute_rs_feature(
            rs_tsd,
            ep_post,
            rs_metric,
            threshold_val=threshold_val,
            threshold_sd=threshold_sd,
            baseline_tsd=rs_tsd.restrict(ep_pre),
        )
        delta_rs = metric_post - metric_pre

        assembly_scores.append((t_idx, delta_rs, rs_tsd))

    if sort_by == "rs":
        assembly_scores.sort(key=lambda x: x[1], reverse=True)  # Delta RS descending
    elif sort_by == "variance":
        assembly_scores.sort(key=lambda x: x[0])  # PC index ascending (0, 1, 2...)

    return assembly_scores


# Example usage:
if __name__ == "__main__":
    # Example DataFrame structure
    example_data = {
        "path": ["/path1/", "/path2/", "/path3/", "/path4/"],
        "name": ["Mouse245", "Mouse246", "Mouse247", "Mouse245"],
        "manipe": ["SubMFB", "SubMFB", "SubPAG", "SubMFB"],
        "group": ["LFP", "Neurons", "LFP", "ECG"],
        "Treatment": ["CNO1", "CNO2", "CNO1", "Saline"],
        "Session": ["EXT-24h", "baseline", "EXT-24h", "training"],
    }

    df = pd.DataFrame(example_data)
    print("Original DataFrame:")
    print(df)
    print("\n")

    # Test different filtering options
    try:
        # Filter by mice numbers
        result1 = restrict_path_for_experiment(df, "nMice", [245, 246])
        print("Filtered by mice:")
        print(result1[["name", "manipe"]])
        print("\n")

        # Filter by group
        result2 = restrict_path_for_experiment(df, "Group", "LFP")
        print("Filtered by group:")
        print(result2[["name", "group"]])
        print("\n")

        # Filter by treatment
        result3 = restrict_path_for_experiment(df, "Treatment", "CNO1")
        print("Filtered by treatment:")
        print(result3[["name", "Treatment"]])
        print("\n")

        # Filter by session
        result4 = restrict_path_for_experiment(df, "Session", "EXT")
        print("Filtered by session (contains 'EXT'):")
        print(result4[["name", "Session"]])
        print("\n")

        # Test merging DataFrames
        merged = merge_path_for_experiment(result1, result2)
        print("Merged DataFrames:")
        print(merged[["name", "manipe", "group"]])

    except Exception as e:
        print(f"Error: {e}")
# %% End of MOBS_Functions.py
