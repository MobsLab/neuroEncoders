import logging
import math
import os
import sys
import warnings
from dataclasses import dataclass, field
from functools import reduce
from typing import Dict, List, Literal, Optional, Tuple, Union

import dill as pickle
import numpy as np
import pandas as pd
import pynapple as nap
import xarray as xr
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from tqdm import tqdm

from neuroencoders.importData import import_clusters
from neuroencoders.importData.epochs_management import (
    get_epochs_mask,
    inEpochs,
    inEpochsMask,
)
from neuroencoders.simpleBayes import butils
from neuroencoders.utils.global_classes import (
    Project,
    SpatialConstraintsMixin,
    TuningCurvesPlotter,
)


@dataclass
class DecoderConfig:
    """Configuration class for Pynapple-backed Bayesian decoder.

    Preserves all legacy DecoderConfig fields for retro-compatibility while
    adding Pynapple tuning, smoothing, and chunked-decoding controls.
    """

    # Legacy parameters (kept for retro-compatibility)
    bandwidth: Optional[float] = None
    kernel: str = "gaussian"
    masking_factor: float = 20.0
    min_spikes_threshold: int = 5
    regularization_factor: float = 1e-8
    empty_unit_value: float = 1e-5
    sigma: float = 0.25
    maxPos: Optional[Tuple[float, float]] = None
    fullBehaviorBandwidth: Optional[float] = None
    target_bayes: Optional[str] = "pos"

    # Pynapple & scalability parameters
    uniform_prior: bool = True
    sliding_window_size: int = 1
    exact_window_alignment: bool = True  # to match ANN behav
    window_anchor: Literal["center", "start", "end"] = "center"
    exclude_cluster_zero: bool = False
    smooth_sigma_bins: float = 1.5
    decoding_mode: Literal["argmax", "local_expectation", "expectation"] = "argmax"
    chunk_size_bins: int = 10000
    filter_test_by_speed: bool = False

    # Store unexpected kwargs here if needed
    extra_kwargs: dict = field(default_factory=dict, init=False, repr=False)
    update_symlink: bool = False

    def __init__(self, **kwargs):
        valid_fields = {f.name for f in self.__dataclass_fields__.values() if f.init}
        for key in valid_fields:
            if key in kwargs:
                setattr(self, key, kwargs.pop(key))
            else:
                setattr(self, key, self.__dataclass_fields__[key].default)
        self.extra_kwargs = kwargs

    def __repr__(self):
        fields = {
            f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()
        }
        return f"DecoderConfig({fields})"


def _epochs_to_interval_set(
    epochs: Union[List, np.ndarray, nap.IntervalSet],
) -> nap.IntervalSet:
    """Convert neuroencoders epoch formats to a sorted, non-overlapping nap.IntervalSet."""
    if isinstance(epochs, nap.IntervalSet):
        return epochs

    arr = np.asarray(epochs, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return nap.IntervalSet(start=[], end=[])
    if arr.size % 2 != 0:
        raise ValueError(
            f"Epochs must contain an even number of timestamps, got {arr.size}."
        )

    pairs = arr.reshape(-1, 2)
    pairs = pairs[pairs[:, 1] > pairs[:, 0]]
    if pairs.shape[0] == 0:
        return nap.IntervalSet(start=[], end=[])

    order = np.argsort(pairs[:, 0])
    pairs = pairs[order]

    merged_starts = [float(pairs[0, 0])]
    merged_ends = [float(pairs[0, 1])]
    for s, e in pairs[1:]:
        s_f, e_f = float(s), float(e)
        if s_f <= merged_ends[-1]:
            merged_ends[-1] = max(merged_ends[-1], e_f)
        else:
            merged_starts.append(s_f)
            merged_ends.append(e_f)

    return nap.IntervalSet(
        start=np.asarray(merged_starts, dtype=np.float64),
        end=np.asarray(merged_ends, dtype=np.float64),
    )


def _mask_to_interval_set(
    timestamps: np.ndarray,
    mask: np.ndarray,
    base_epochs: Optional[Union[List, np.ndarray, nap.IntervalSet]] = None,
) -> nap.IntervalSet:
    """Convert a boolean sample mask on timestamps into a clean nap.IntervalSet."""
    t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if t.size == 0 or m.size == 0 or not np.any(m):
        return nap.IntervalSet(start=[], end=[])

    dt = float(np.nanmedian(np.diff(t))) if t.size > 1 else (1.0 / 30.0)
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0 / 30.0

    padded = np.concatenate([[False], m, [False]])
    diffs = np.diff(padded.astype(np.int8))
    starts_idx = np.where(diffs == 1)[0]
    ends_idx = np.where(diffs == -1)[0] - 1

    starts = t[starts_idx] - 0.5 * dt
    ends = t[ends_idx] + 0.5 * dt

    merged_starts = [starts[0]]
    merged_ends = [ends[0]]
    for s, e in zip(starts[1:], ends[1:]):
        if s <= merged_ends[-1]:
            merged_ends[-1] = max(merged_ends[-1], e)
        else:
            merged_starts.append(s)
            merged_ends.append(e)

    iset = nap.IntervalSet(start=np.array(merged_starts), end=np.array(merged_ends))
    if base_epochs is not None:
        base_iset = _epochs_to_interval_set(base_epochs)
        if len(base_iset) > 0:
            iset = iset.intersect(base_iset)
    return iset


def _masked_gaussian_smooth_2d(
    grid: np.ndarray, allowed_mask: np.ndarray, sigma: float
) -> np.ndarray:
    """Normalized 2D Gaussian smoothing that prevents firing rates from bleeding across maze walls."""
    if sigma is None or sigma <= 0:
        return grid * allowed_mask

    mask_f = allowed_mask.astype(np.float64)
    weighted = gaussian_filter(grid * mask_f, sigma=sigma, mode="constant", cval=0.0)
    weights = gaussian_filter(mask_f, sigma=sigma, mode="constant", cval=0.0)

    smoothed = np.divide(
        weighted,
        weights,
        out=np.zeros_like(weighted, dtype=np.float64),
        where=weights > 1e-8,
    )
    return smoothed * mask_f


class Trainer(SpatialConstraintsMixin, TuningCurvesPlotter):
    """
    Unified Trainer class for Bayesian decoding powered by Pynapple.

    Maintains full retro-compatibility with SpatialConstraintsMixin,
    TuningCurvesPlotter, and existing neuroencoders training/decoding pipelines
    while scaling to large grids and multi-hour sleep recordings via chunked decoding.
    """

    def __init__(
        self,
        projectPath: Project,
        config: Optional[DecoderConfig] = None,
        phase: Optional[
            Literal[
                "all",
                "pre",
                "preNoHab",
                "hab",
                "cond",
                "post",
                "postNoExtinction",
                "extinction",
            ]
        ] = None,
        verbose: bool = True,
        maze_params=None,
        **kwargs,
    ):
        SpatialConstraintsMixin.__init__(self, maze_params=maze_params)
        TuningCurvesPlotter.__init__(self)

        self.phase = phase
        self.suffix = "_" + phase if phase else ""
        self.projectPath = projectPath
        self.config = config or DecoderConfig(**kwargs)

        data_helper = kwargs.get("data_helper", None)
        if (
            data_helper is not None
            and hasattr(data_helper, "clusterData")
            and data_helper.clusterData is not None
        ):
            self.clusterData = data_helper.clusterData
        else:
            dh_clusters = self._cluster_data_from_data_helper(data_helper)
            if dh_clusters is not None:
                self.clusterData = dh_clusters
            else:
                self.clusterData = import_clusters.load_spike_sorting(
                    self.projectPath, phase=phase
                )

        self.verbose = verbose

        logging.basicConfig(
            level=logging.INFO if verbose else logging.WARNING,
            format="%(asctime)s - %(levelname)s - %(message)s",
        )
        self.logger = logging.getLogger(__name__)

        if self.config.target_bayes == "pos":
            self.feature_dim = 2
        else:
            raise NotImplementedError(
                "Only 'pos' target is implemented currently for bayes trainer."
            )

        try:
            self.folderResult = os.path.join(self.projectPath.folderResult)
            self.folderResultSleep = os.path.join(self.projectPath.folderResultSleep)
        except AttributeError:
            self.folderResult = os.path.join(self.projectPath.experimentPath, "results")
            self.folderResultSleep = os.path.join(
                self.projectPath.experimentPath, "results_Sleep"
            )
        os.makedirs(self.folderResult, exist_ok=True)
        os.makedirs(self.folderResultSleep, exist_ok=True)

        self.spike_matrices = None
        self.ordered_neurons = None
        self.place_fields = None
        self._cached_tsgroup: Optional[nap.TsGroup] = None
        self._has_soft_labels: Optional[bool] = None
        self._spikeMatLabels: Optional[np.ndarray] = None
        self._spikeMatTimes: Optional[np.ndarray] = None

    @property
    def spikeMatLabels(self) -> np.ndarray:
        if self._spikeMatLabels is None:
            self._init_spike_matrices()
        return self._spikeMatLabels

    @spikeMatLabels.setter
    def spikeMatLabels(self, value: np.ndarray) -> None:
        self._spikeMatLabels = value

    @property
    def spikeMatTimes(self) -> np.ndarray:
        if self._spikeMatTimes is None:
            self._init_spike_matrices()
        return self._spikeMatTimes

    @spikeMatTimes.setter
    def spikeMatTimes(self, value: np.ndarray) -> None:
        self._spikeMatTimes = value

    # ------------------------------------------------------------------
    # Spike & Position Data Helpers
    # ------------------------------------------------------------------

    def _load_linear_spike_sorting(self):
        """Load spike sorting data from project path. Bulk, not tetrode-wise."""
        self.logger.info("Loading linear spike sorting data...")
        cluster_data = import_clusters._load_linear_spike_sorting_from_clu(
            self.projectPath, flatten=True
        )
        self.linear_spike_labels = cluster_data["Spike_labels"]
        self.linear_spike_index = cluster_data["Spike_index"]

    def _load_shankwise_spike_sorting(self):
        """Load spike sorting data from project path. Shankwise."""
        self.logger.info("Loading shankwise spike sorting data...")
        cluster_data = import_clusters._load_linear_spike_sorting_from_clu(
            self.projectPath, flatten=False
        )
        self.spike_labels = cluster_data["Spike_labels"]
        self.spike_index = cluster_data["Spike_index"]

    def _extract_positions_array(self, behaviorData: Dict) -> np.ndarray:
        """Safely retrieve 2D positions from behaviorData."""
        try:
            pos = behaviorData["old_positions"][:, : self.feature_dim]
        except KeyError:
            pos = behaviorData["Positions"][:, : self.feature_dim]
        return np.asarray(pos, dtype=np.float64)

    def _get_max_pos(self, behaviorData: Dict) -> float:
        """Compute maximum valid coordinate across positions."""
        pos = self._extract_positions_array(behaviorData)
        valid = pos[~np.isnan(pos).any(axis=1)]
        if valid.size == 0:
            return 1.0
        max_val = float(np.max(valid))
        return max_val if max_val > 0 else 1.0

    def _save_training_data(self, behaviorData: Dict) -> None:
        """Saves valid speed-filtered training positions from behaviorData."""
        if hasattr(self, "training_data"):
            return

        pos_times = np.asarray(behaviorData["positionTime"][:, 0], dtype=np.float64)
        speed_mask = (
            np.asarray(behaviorData["Times"]["speedFilter"]).astype(bool).flatten()
        )
        epoch_mask = (
            inEpochsMask(pos_times, behaviorData["Times"]["trainEpochs"])
            .astype(bool)
            .flatten()
        )
        tot_mask = speed_mask & epoch_mask

        full_training_true_positions = self._extract_positions_array(behaviorData)[
            tot_mask
        ]
        self.training_data = full_training_true_positions
        self.logger.info(
            f"Training data saved with {full_training_true_positions.shape} valid positions."
        )

    def _get_training_filepath(self, is_predicted: bool, winMS: Optional[int]) -> str:
        """Returns the filepath for saving Bayes matrices."""
        if is_predicted and winMS is None:
            raise ValueError("winMS must be provided when is_predicted is True.")
        filename = (
            f"bayesMatrices_predicted_{winMS}.pkl"
            if is_predicted
            else "bayesMatrices.pkl"
        )
        return os.path.join(self.folderResult, filename)

    def _prepare_filtered_positions(
        self, behaviorData: Dict, onTheFlyCorrection: bool
    ) -> Tuple[np.ndarray, float]:
        """Prepares speed-filtered and normalized positions for training."""
        if "Bandwidth" in behaviorData:
            self.config.fullBehaviorBandwidth = behaviorData["Bandwidth"]

        pos_times = np.asarray(behaviorData["positionTime"][:, 0], dtype=np.float64)
        speed_mask = (
            np.asarray(behaviorData["Times"]["speedFilter"]).astype(bool).flatten()
        )
        epoch_mask = (
            inEpochsMask(pos_times, behaviorData["Times"]["trainEpochs"])
            .astype(bool)
            .flatten()
        )
        raw_pos = self._extract_positions_array(behaviorData)
        max_pos = self._get_max_pos(behaviorData)

        valid_mask = speed_mask & epoch_mask & (~np.isnan(raw_pos).any(axis=1))
        positions = raw_pos[valid_mask]
        if onTheFlyCorrection:
            positions = positions / max_pos
        return positions, max_pos

    def _check_soft_labels(self) -> bool:
        """Detect whether Spike_labels contain fractional probabilities vs hard 0/1 assignments."""
        if self._has_soft_labels is not None:
            return self._has_soft_labels

        for labels in self.clusterData["Spike_labels"]:
            arr = np.asarray(labels)
            if arr.size == 0:
                continue
            if not np.allclose(arr, np.round(arr), atol=1e-5):
                self._has_soft_labels = True
                return True
        self._has_soft_labels = False
        return False

    def _build_spike_tsgroup(self) -> nap.TsGroup:
        """Build and cache a Pynapple TsGroup across all tetrodes and clusters."""
        if self._cached_tsgroup is not None:
            return self._cached_tsgroup

        ts_dict = {}
        unit_idx = 0
        for st_arr, lbl_arr in zip(
            self.clusterData["Spike_times"], self.clusterData["Spike_labels"]
        ):
            st = np.asarray(st_arr, dtype=np.float64).reshape(-1)
            lbl = np.asarray(lbl_arr)
            n_clusters = lbl.shape[1]
            for clu_idx in range(n_clusters):
                spike_mask = lbl[:, clu_idx] > 0.5
                unit_spikes = np.sort(st[spike_mask])
                ts_dict[unit_idx] = nap.Ts(t=unit_spikes)
                unit_idx += 1

        self._cached_tsgroup = nap.TsGroup(ts_dict)
        return self._cached_tsgroup

    def _build_binned_spike_tsdframe(
        self,
        bin_edges: np.ndarray,
        as_rate: bool = False,
        epochs: Optional[nap.IntervalSet] = None,
    ) -> nap.TsdFrame:
        """
        Vectorized O(N log M) spike binner supporting both binary and soft cluster labels.
        Returns a nap.TsdFrame of shape (n_bins, total_units) at bin centers.
        """
        bin_edges = np.asarray(bin_edges, dtype=np.float64)
        n_bins = len(bin_edges) - 1
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_widths = np.diff(bin_edges)[:, None]

        total_units = sum(lbl.shape[1] for lbl in self.clusterData["Spike_labels"])
        counts = np.zeros((n_bins, total_units), dtype=np.float64)

        col_offset = 0
        for st_arr, lbl_arr in zip(
            self.clusterData["Spike_times"], self.clusterData["Spike_labels"]
        ):
            st = np.asarray(st_arr, dtype=np.float64).reshape(-1)
            lbl = np.asarray(lbl_arr, dtype=np.float64)
            n_clusters = lbl.shape[1]

            if st.size > 0 and n_clusters > 0:
                idx = np.searchsorted(bin_edges, st, side="right") - 1
                valid = (idx >= 0) & (idx < n_bins)
                valid_idx = idx[valid]
                valid_lbl = lbl[valid]
                for c in range(n_clusters):
                    w = valid_lbl[:, c]
                    nz = w > 0
                    if np.any(nz):
                        counts[:, col_offset + c] = np.bincount(
                            valid_idx[nz], weights=w[nz], minlength=n_bins
                        )
            col_offset += n_clusters

        data = counts / bin_widths if as_rate else counts
        return nap.TsdFrame(
            t=bin_centers,
            d=data,
            columns=list(range(total_units)),
            time_support=epochs,
        )

    def _get_grid_edges_and_centers(
        self, scale: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (x_bin_edges, y_bin_edges, x_centers, y_centers) matching SpatialConstraintsMixin."""
        x_bin_edges = np.linspace(0.0, scale, self.GRID_W + 1)
        y_bin_edges = np.linspace(0.0, scale, self.GRID_H + 1)
        x_centers = 0.5 * (x_bin_edges[:-1] + x_bin_edges[1:])
        y_centers = 0.5 * (y_bin_edges[:-1] + y_bin_edges[1:])
        return x_bin_edges, y_bin_edges, x_centers, y_centers

    def _build_xarray_tuning_curves(
        self, bayesMatrices: Dict, allowed_mask: np.ndarray
    ) -> xr.DataArray:
        """Reconstruct a Pynapple-compatible xarray.DataArray (unit, x, y) from bayesMatrices."""
        if "tuningCurvesXR" in bayesMatrices and isinstance(
            bayesMatrices["tuningCurvesXR"], xr.DataArray
        ):
            return bayesMatrices["tuningCurvesXR"]

        x_centers, y_centers = bayesMatrices["bins"]
        rate_list_2d = []
        for tetrode_rates in bayesMatrices["rateFunctions"]:
            for rf in tetrode_rates:
                clean_rf = (
                    np.nan_to_num(rf, nan=0.0, posinf=0.0, neginf=0.0) * allowed_mask
                )
                rate_list_2d.append(clean_rf.T)

        tc_array = np.stack(rate_list_2d, axis=0)  # (n_units, GRID_W, GRID_H)
        return xr.DataArray(
            tc_array,
            dims=["unit", "x", "y"],
            coords={
                "unit": np.arange(tc_array.shape[0]),
                "x": np.asarray(x_centers, dtype=np.float64),
                "y": np.asarray(y_centers, dtype=np.float64),
            },
        )

    def _init_spike_matrices(self) -> None:
        """Lazily initializes consolidated spike label and time matrices only if accessed."""
        if self._spikeMatLabels is not None and self._spikeMatTimes is not None:
            return

        labels_list = self.clusterData["Spike_labels"]
        times_list = self.clusterData["Spike_times"]

        nb_spikes = [a.shape[0] for a in labels_list]
        nb_neurons = [a.shape[1] for a in labels_list]

        spike_mat_labels = np.zeros((sum(nb_spikes), sum(nb_neurons)))
        spike_mat_times = np.zeros((sum(nb_spikes), 1))

        curr_spike = 0
        curr_neuron = 0
        for labels, times in zip(labels_list, times_list):
            n_s, n_n = labels.shape
            spike_mat_labels[
                curr_spike : curr_spike + n_s, curr_neuron : curr_neuron + n_n
            ] = labels
            spike_mat_times[curr_spike : curr_spike + n_s, :] = times
            curr_spike += n_s
            curr_neuron += n_n

        spike_order = np.argsort(spike_mat_times[:, 0])
        self._spikeMatLabels = spike_mat_labels[spike_order, :]
        self._spikeMatTimes = spike_mat_times[spike_order, :]

    def _build_occupation_map(
        self, positions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, List]:
        """Build 2D occupation map and inverse occupation map respecting allowed_mask."""
        if self.config.bandwidth is None and len(positions) > 0:
            n_samples = len(positions)
            bandwidth = n_samples ** (-1 / (2 + 4)) * np.std(positions, axis=0)
            self.config.bandwidth = float(np.mean(bandwidth))

        valid_max = float(np.nanmax(positions)) if len(positions) > 0 else 1.0
        grid_scale = 1.0 if valid_max <= 1.05 else valid_max
        x_bin_edges, y_bin_edges, x_centers, y_centers = (
            self._get_grid_edges_and_centers(scale=grid_scale)
        )
        grid_feature = np.meshgrid(x_centers, y_centers, indexing="xy")

        allowed_mask = self.get_allowed_mask(use_tensorflow=False).astype(np.float64)
        if len(positions) > 0:
            occ_counts, _, _ = np.histogram2d(
                positions[:, 0], positions[:, 1], bins=(x_bin_edges, y_bin_edges)
            )
            occ_raw = _masked_gaussian_smooth_2d(
                occ_counts.T.astype(np.float64),
                allowed_mask,
                sigma=self.config.smooth_sigma_bins,
            )
        else:
            occ_raw = allowed_mask.copy()

        occ_sum = float(np.sum(occ_raw))
        occupation = (
            occ_raw / occ_sum
            if occ_sum > 0
            else (allowed_mask / max(float(np.sum(allowed_mask)), 1.0))
        )

        occ_max = float(np.max(occupation))
        if occ_max > 0:
            occupation_threshold = occ_max / self.config.masking_factor
            sigma = max(0.25 * occupation_threshold, 1e-12)
            density_mask = 1.0 / (
                1.0 + np.exp(-(occupation - occupation_threshold) / sigma)
            )
        else:
            density_mask = np.ones_like(occupation)

        combined_mask = density_mask * allowed_mask
        eps = self.config.regularization_factor / max(float(np.sum(allowed_mask)), 1.0)
        occupation_reg = occupation + eps * allowed_mask
        occupation_reg /= np.sum(occupation_reg)

        occupation_inverse = (
            np.divide(
                1.0,
                occupation_reg,
                out=np.zeros_like(occupation_reg),
                where=(occupation_reg > 0),
            )
            * combined_mask
        )

        if self.verbose:
            self._log_masking_stats(
                allowed_mask, density_mask, combined_mask, occupation
            )

        return occupation_inverse, occupation, grid_feature

    def _log_masking_stats(self, spatial_mask, density_mask, combined_mask, occupation):
        """Log occupation masking statistics."""
        self.logger.info(
            f"Occupation map stats:\n"
            f"  - Max occupation: {np.max(occupation):.4f}\n"
            f"  - Spatial constraint allows: {100 * np.mean(spatial_mask):.2f}% of space\n"
            f"  - Density masking allows: {100 * np.mean(density_mask):.2f}% of space\n"
            f"  - Total effective space: {100 * np.mean(combined_mask):.2f}%"
        )

    def _compute_rate_function(
        self,
        spike_positions: np.ndarray,
        gridFeature: List,
        final_occupation: np.ndarray,
        n_spikes: int,
        learning_time: float,
    ) -> np.ndarray:
        """Compute spatial firing rate map (Hz) for a set of spike positions."""
        allowed_mask = self.get_allowed_mask(use_tensorflow=False).astype(np.float64)
        if n_spikes < self.config.min_spikes_threshold:
            if n_spikes == 0:
                warnings.warn("No spikes found, using uniform rate")
                rate_map = allowed_mask * (
                    self.config.regularization_factor / max(final_occupation.size, 1)
                )
                s = np.sum(rate_map)
                return rate_map / s if s > 0 else rate_map
            warnings.warn(f"Only {len(spike_positions)} spikes, using uniform rate")
            return allowed_mask * self.config.empty_unit_value

        x_centers = np.unique(gridFeature[0])
        y_centers = np.unique(gridFeature[1])
        dx = float(np.mean(np.diff(x_centers))) if len(x_centers) > 1 else 1.0
        dy = float(np.mean(np.diff(y_centers))) if len(y_centers) > 1 else 1.0
        x_edges = np.concatenate(
            [
                [x_centers[0] - 0.5 * dx],
                0.5 * (x_centers[:-1] + x_centers[1:]),
                [x_centers[-1] + 0.5 * dx],
            ]
        )
        y_edges = np.concatenate(
            [
                [y_centers[0] - 0.5 * dy],
                0.5 * (y_centers[:-1] + y_centers[1:]),
                [y_centers[-1] + 0.5 * dy],
            ]
        )

        spike_hist, _, _ = np.histogram2d(
            spike_positions[:, 0], spike_positions[:, 1], bins=(x_edges, y_edges)
        )
        rate_map = _masked_gaussian_smooth_2d(
            spike_hist.T.astype(np.float64),
            allowed_mask,
            sigma=self.config.smooth_sigma_bins,
        )
        eps = self.config.empty_unit_value / max(float(np.sum(allowed_mask)), 1.0)
        rate_map = (rate_map + eps) * allowed_mask
        rate_map /= np.sum(rate_map)
        rate_map = (n_spikes * np.multiply(rate_map, final_occupation)) / max(
            float(learning_time), 1e-6
        )
        return rate_map

    def _align_speed_filters(self, behaviorData: Dict, **kwargs) -> List[np.ndarray]:
        """Align speedFilter to each tetrode's spike timestamps using vectorized binary search."""
        pos_times = np.asarray(behaviorData["positionTime"][:, 0], dtype=np.float64)
        speed_arr = (
            np.asarray(behaviorData["Times"]["speedFilter"]).astype(bool).flatten()
        )
        speed_filters = []
        matching_pos_indices_all = []

        for tetrode_idx in range(len(self.clusterData["Spike_labels"])):
            st = np.asarray(
                self.clusterData["Spike_times"][tetrode_idx][:, 0], dtype=np.float64
            )
            idx_r = np.clip(np.searchsorted(pos_times, st), 0, len(pos_times) - 1)
            idx_l = np.clip(idx_r - 1, 0, len(pos_times) - 1)
            choose_l = np.abs(pos_times[idx_l] - st) <= np.abs(pos_times[idx_r] - st)
            matching_idx = np.where(choose_l, idx_l, idx_r)

            speed_filters.append(speed_arr[matching_idx])
            matching_pos_indices_all.append(matching_idx)

        is_predicted = kwargs.get("is_predicted", False)
        winMS = kwargs.get("winMS", None)
        if is_predicted and winMS is None:
            raise ValueError("winMS must be provided when is_predicted is True.")
        filename = (
            f"matching_pos_indices_all_predicted_{winMS}.pkl"
            if is_predicted
            else "matching_pos_indices_all.pkl"
        )
        with open(os.path.join(self.folderResult, filename), "wb") as f:
            pickle.dump(matching_pos_indices_all, f)

        return speed_filters

    def _get_filtered_positions(
        self,
        tetrode_idx: int,
        speed_filter: np.ndarray,
        behaviorData: Dict,
        onTheFlyCorrection: bool,
        maxPos: Optional[float] = None,
    ) -> np.ndarray:
        """Get speed- and train-epoch-filtered spike positions for a tetrode."""
        valid_indices = reduce(
            np.intersect1d,
            (
                np.where(speed_filter),
                inEpochs(
                    self.clusterData["Spike_times"][tetrode_idx][:, 0],
                    behaviorData["Times"]["trainEpochs"],
                ),
            ),
        )
        positions = self.clusterData["Spike_positions"][tetrode_idx][valid_indices]
        if onTheFlyCorrection and maxPos is not None:
            positions = positions / maxPos
        return positions[~np.isnan(positions).any(axis=1)]

    def _process_cluster(
        self,
        tetrode_idx: int,
        cluster_idx: int,
        speed_filter: np.ndarray,
        behaviorData: Dict,
        gridFeature: List,
        final_occupation: np.ndarray,
        raw_occupation: np.ndarray,
        onTheFlyCorrection: bool,
        maxPos: Optional[float] = None,
        **kwargs,
    ) -> Dict:
        """Process a single cluster (retro-compatible helper)."""
        cluster_spikes = (
            self.clusterData["Spike_labels"][tetrode_idx][:, cluster_idx] == 1
        )
        valid_indices = reduce(
            np.intersect1d,
            (
                np.where(speed_filter),
                np.where(cluster_spikes),
                inEpochs(
                    self.clusterData["Spike_times"][tetrode_idx][:, 0],
                    behaviorData["Times"]["trainEpochs"],
                ),
            ),
        )
        cluster_positions = self.clusterData["Spike_positions"][tetrode_idx][
            valid_indices
        ]
        if onTheFlyCorrection and maxPos is not None:
            cluster_positions = cluster_positions / maxPos
        cluster_positions = cluster_positions[~np.isnan(cluster_positions).any(axis=1)]

        rate_function = self._compute_rate_function(
            cluster_positions,
            gridFeature,
            final_occupation,
            len(cluster_positions),
            behaviorData["Times"]["learning"],
        )
        mutual_info = self._compute_mutual_info(rate_function, raw_occupation, **kwargs)
        return {
            "rate": rate_function,
            "positions": cluster_positions,
            "mutual_info": mutual_info,
        }

    def _process_tetrode(
        self,
        tetrode_idx: int,
        speed_filter: np.ndarray,
        behaviorData: Dict,
        gridFeature: List,
        final_occupation: np.ndarray,
        raw_occupation: np.ndarray,
        onTheFlyCorrection: bool,
        maxPos: Optional[float] = None,
        **kwargs,
    ) -> Dict:
        """Process all clusters on a single tetrode (retro-compatible helper)."""
        tetrode_positions = self._get_filtered_positions(
            tetrode_idx, speed_filter, behaviorData, onTheFlyCorrection, maxPos
        )
        marginal_rate = self._compute_rate_function(
            tetrode_positions,
            gridFeature,
            final_occupation,
            len(tetrode_positions),
            behaviorData["Times"]["learning"],
        )
        n_clusters = self.clusterData["Spike_labels"][tetrode_idx].shape[1]
        local_rates, spike_positions, mutual_info = [], [], []
        for cluster_idx in range(n_clusters):
            res = self._process_cluster(
                tetrode_idx=tetrode_idx,
                cluster_idx=cluster_idx,
                speed_filter=speed_filter,
                behaviorData=behaviorData,
                gridFeature=gridFeature,
                final_occupation=final_occupation,
                raw_occupation=raw_occupation,
                onTheFlyCorrection=onTheFlyCorrection,
                maxPos=maxPos,
                **kwargs,
            )
            local_rates.append(res["rate"])
            spike_positions.append(res["positions"])
            mutual_info.append(res["mutual_info"])

        return {
            "marginal_rate": marginal_rate,
            "local_rates": local_rates,
            "spike_positions": spike_positions,
            "mutual_info": mutual_info,
        }

    def _prepare_spike_data(
        self,
        behaviorData: Dict,
        useTrain: bool,
        useTest: bool,
        sleepEpochs: List,
        save_as_pickle: bool = True,
    ) -> Tuple[List, List]:
        """Prepare spike timestamps and cluster labels for specified epochs."""
        n_tetrodes = len(self.clusterData["Spike_times"])
        clusters_time = []
        clusters = []

        for tetrode in range(n_tetrodes):
            epochMask = get_epochs_mask(
                times=self.clusterData["Spike_times"][tetrode][:, 0],
                behaviorData=behaviorData,
                useTrain=useTrain,
                useTest=useTest,
                sleepEpochs=sleepEpochs,
            )
            clusters_time.append(self.clusterData["Spike_times"][tetrode][epochMask])
            clusters.append(self.clusterData["Spike_labels"][tetrode][epochMask])

        if save_as_pickle:
            with open(
                os.path.join(
                    self.folderResult,
                    f"clusters_time{self.suffix}_wTrain_{useTrain}.pkl",
                ),
                "wb",
            ) as f:
                pickle.dump(clusters_time, f, protocol=pickle.HIGHEST_PROTOCOL)
            with open(
                os.path.join(
                    self.folderResult, f"clusters{self.suffix}_wTrain_{useTrain}.pkl"
                ),
                "wb",
            ) as f:
                pickle.dump(clusters, f, protocol=pickle.HIGHEST_PROTOCOL)

        return clusters_time, clusters

    def _prepare_bayesian_terms(self, bayesMatrices: Dict, windowSize: float) -> Dict:
        """Prepare log-likelihood and prior terms from bayesMatrices."""
        occupation = bayesMatrices["occupation"]
        marginal_rate_functions = bayesMatrices["marginalRateFunctions"]
        rate_functions = bayesMatrices["rateFunctions"]

        allowed_mask = self.get_allowed_mask(use_tensorflow=False).astype(np.float64)
        occupation = occupation * allowed_mask

        occ_max = float(np.max(occupation))
        if occ_max > 0:
            occupation_threshold = occ_max / self.config.masking_factor
            sigma = max(self.config.sigma * occupation_threshold, 1e-12)
            density_mask = 1.0 / (
                1.0 + np.exp(-(occupation - occupation_threshold) / sigma)
            )
        else:
            density_mask = np.ones_like(occupation)

        combined_mask = allowed_mask * density_mask
        pos_occ = occupation[occupation > 0]
        min_occ = float(np.min(pos_occ)) if len(pos_occ) > 0 else 1e-8
        log_occupation = np.log(occupation + min_occ * 1e-4)

        log_poisson_sum = np.zeros_like(occupation, dtype=np.float64)
        for mrf in marginal_rate_functions:
            clipped_rates = np.clip(mrf, 1e-10, 500.0)
            log_poisson_sum += -windowSize * clipped_rates

        log_rf = []
        for tet_rates in rate_functions:
            tet_log_rf = []
            for rate_map in tet_rates:
                nonzero = rate_map[rate_map > 0]
                reg = (
                    float(np.percentile(nonzero, 1))
                    if len(nonzero) > 0
                    else self.config.regularization_factor
                )
                regularized = combined_mask * np.maximum(rate_map, reg * 0.1) + (
                    1.0 - combined_mask
                ) * (reg * 0.1)
                tet_log_rf.append(np.log(regularized))
            log_rf.append(tet_log_rf)

        return {
            "all_poisson": log_poisson_sum,
            "log_rf": log_rf,
            "log_occupation": log_occupation,
            "mask": combined_mask,
        }

    def _run_parallel_decoding(
        self,
        timeStepPred: np.ndarray,
        windowSize: float,
        clusters_time: List,
        clusters: List,
        log_terms: Dict,
        save_posteriors: bool = False,
    ) -> Tuple:
        """Delegate decoding to Pynapple-backed parallel_pred_as_NN."""
        spatial_shape = log_terms["all_poisson"].shape if save_posteriors else None
        return parallel_pred_as_NN(
            timeStepPred,
            windowSize,
            log_terms["all_poisson"],
            clusters,
            clusters_time,
            log_terms["log_rf"],
            log_terms["log_occupation"],
            return_full_posteriors=save_posteriors,
            spatial_shape=spatial_shape,
            mode=self.config.decoding_mode,
        )

    def _validate_posterior_maps(self, posterior_maps: np.ndarray):
        """Validate computed posterior maps for NaNs, infs, and normalization."""
        validation_results = {
            "shape": posterior_maps.shape,
            "total_memory_gb": posterior_maps.nbytes / (1024**3),
            "has_nan": bool(np.any(np.isnan(posterior_maps))),
            "has_inf": bool(np.any(np.isinf(posterior_maps))),
            "has_negative": bool(np.any(posterior_maps < 0)),
            "min_sum": float(np.min(np.sum(posterior_maps, axis=(1, 2)))),
            "max_sum": float(np.max(np.sum(posterior_maps, axis=(1, 2)))),
            "mean_max_prob": float(
                np.mean(np.max(posterior_maps.reshape(len(posterior_maps), -1), axis=1))
            ),
        }
        self.logger.info(
            f"Posterior validation: shape={validation_results['shape']}, "
            f"sum=[{validation_results['min_sum']:.3f}, {validation_results['max_sum']:.3f}], "
            f"mean_max_prob={validation_results['mean_max_prob']:.3f}"
        )

    # ------------------------------------------------------------------
    # Training & Tuning Curve Estimation (Pynapple)
    # ------------------------------------------------------------------
    def train(
        self,
        behaviorData: Dict,
        onTheFlyCorrection: bool = False,
        save: bool = True,
        **kwargs,
    ) -> Dict:
        """
        Build speed-filtered 2D place fields and occupancy maps using Pynapple's
        `compute_tuning_curves`, without redundant per-tetrode spike alignment loops.
        """
        is_predicted = kwargs.get("is_predicted", False)
        winMS = kwargs.get("winMS")
        filepath = self._get_training_filepath(is_predicted, winMS)

        self._save_training_data(behaviorData)
        self.logger.info("Starting Pynapple Bayesian training process...")

        pos_times = np.asarray(behaviorData["positionTime"][:, 0], dtype=np.float64)
        raw_pos = self._extract_positions_array(behaviorData)
        max_pos = self._get_max_pos(behaviorData)
        pos_norm = raw_pos / max_pos if onTheFlyCorrection else raw_pos.copy()

        speed_mask = (
            np.asarray(behaviorData["Times"]["speedFilter"]).astype(bool).flatten()
        )
        epoch_mask = (
            inEpochsMask(pos_times, behaviorData["Times"]["trainEpochs"])
            .astype(bool)
            .flatten()
        )
        valid_pos_mask = speed_mask & epoch_mask & (~np.isnan(pos_norm).any(axis=1))
        if not np.any(valid_pos_mask):
            raise ValueError("No valid speed-filtered positions found in trainEpochs.")

        valid_max = float(np.nanmax(pos_norm[valid_pos_mask]))
        grid_scale = 1.0 if valid_max <= 1.05 else max_pos
        x_bin_edges, y_bin_edges, x_centers, y_centers = (
            self._get_grid_edges_and_centers(scale=grid_scale)
        )

        train_speed_iset = _mask_to_interval_set(
            pos_times,
            valid_pos_mask,
            base_epochs=behaviorData["Times"]["trainEpochs"],
        )

        clean_pos = np.where(np.isnan(pos_norm), 0.0, pos_norm)
        pos_tsdframe = nap.TsdFrame(
            t=pos_times,
            d=clean_pos[:, :2],
            columns=["x", "y"],
        )

        use_soft = self._check_soft_labels()
        spike_group = self._build_spike_tsgroup()
        if not use_soft:
            tc_xr = nap.compute_tuning_curves(
                data=spike_group,
                features=pos_tsdframe,
                bins=(x_bin_edges, y_bin_edges),
                epochs=train_speed_iset,
                feature_names=["x", "y"],
            )
        else:
            dt = float(np.nanmedian(np.diff(pos_times)))
            pos_edges = np.concatenate(
                [
                    [pos_times[0] - 0.5 * dt],
                    0.5 * (pos_times[:-1] + pos_times[1:]),
                    [pos_times[-1] + 0.5 * dt],
                ]
            )
            binned_rates = self._build_binned_spike_tsdframe(pos_edges, as_rate=True)
            tc_xr = nap.compute_tuning_curves(
                data=binned_rates,
                features=pos_tsdframe,
                bins=(x_bin_edges, y_bin_edges),
                epochs=train_speed_iset,
                feature_names=["x", "y"],
            )

        allowed_mask = self.get_allowed_mask(use_tensorflow=False).astype(np.float64)
        pos_restricted = pos_tsdframe.restrict(train_speed_iset).values
        occ_counts, _, _ = np.histogram2d(
            pos_restricted[:, 0],
            pos_restricted[:, 1],
            bins=(x_bin_edges, y_bin_edges),
        )
        occ_raw = _masked_gaussian_smooth_2d(
            occ_counts.T.astype(np.float64),
            allowed_mask,
            sigma=self.config.smooth_sigma_bins,
        )
        occ_sum = float(np.sum(occ_raw))
        occupation = (
            occ_raw / occ_sum
            if occ_sum > 0
            else (allowed_mask / max(float(np.sum(allowed_mask)), 1.0))
        )

        eps_occ = self.config.regularization_factor / max(
            float(np.sum(allowed_mask)), 1.0
        )
        occ_reg = occupation + eps_occ * allowed_mask
        occ_reg /= np.sum(occ_reg)
        occupation_inverse = (
            np.divide(1.0, occ_reg, out=np.zeros_like(occ_reg), where=occ_reg > 0)
            * allowed_mask
        )

        tc_values = np.asarray(tc_xr)
        n_tetrodes = len(self.clusterData["Spike_labels"])

        marginal_rates = []
        local_rates = []
        spike_positions_all = []
        mutual_info_all = []
        smoothed_tc_list = []

        unit_cursor = 0
        for tetrode_idx in range(n_tetrodes):
            n_clusters = self.clusterData["Spike_labels"][tetrode_idx].shape[1]
            tet_local_rates = []
            tet_spike_pos = []
            tet_mi = []

            for clu_idx in range(n_clusters):
                is_unsorted_zero = (
                    self.config.exclude_cluster_zero and clu_idx == 0 and n_clusters > 1
                )
                restricted_t = spike_group[unit_cursor].restrict(train_speed_iset).t
                n_spikes = len(restricted_t)

                if n_spikes > 0:
                    pos_idx = np.clip(
                        np.searchsorted(pos_times, restricted_t), 0, len(pos_times) - 1
                    )
                    clu_positions = pos_norm[pos_idx]
                    clu_positions = clu_positions[~np.isnan(clu_positions).any(axis=1)]
                else:
                    clu_positions = np.empty((0, self.feature_dim), dtype=np.float64)

                raw_unit_tc = np.nan_to_num(
                    tc_values[unit_cursor].T, nan=0.0, posinf=0.0, neginf=0.0
                )
                if is_unsorted_zero or n_spikes < self.config.min_spikes_threshold:
                    if n_spikes == 0 and not is_unsorted_zero:
                        rate_map = allowed_mask * (
                            self.config.regularization_factor
                            / max(allowed_mask.size, 1)
                        )
                    else:
                        rate_map = allowed_mask * self.config.empty_unit_value
                else:
                    rate_map = _masked_gaussian_smooth_2d(
                        raw_unit_tc,
                        allowed_mask,
                        sigma=self.config.smooth_sigma_bins,
                    )
                    floor = self.config.regularization_factor
                    rate_map = np.where(
                        allowed_mask > 0, np.maximum(rate_map, floor), 0.0
                    )

                mi = self._compute_mutual_info(rate_map, occupation, **kwargs)

                tet_local_rates.append(rate_map)
                tet_spike_pos.append(clu_positions)
                tet_mi.append(mi)
                smoothed_tc_list.append(rate_map.T)
                unit_cursor += 1

            tet_marginal = (
                np.sum(tet_local_rates, axis=0)
                if len(tet_local_rates) > 0
                else np.zeros_like(occupation)
            )

            marginal_rates.append(tet_marginal)
            local_rates.append(tet_local_rates)
            spike_positions_all.append(tet_spike_pos)
            mutual_info_all.append(tet_mi)

        smoothed_tc_xr = xr.DataArray(
            np.stack(smoothed_tc_list, axis=0),
            dims=["unit", "x", "y"],
            coords={
                "unit": np.arange(len(smoothed_tc_list)),
                "x": x_centers,
                "y": y_centers,
            },
        )

        bayesMatrices = {
            "occupation": occupation,
            "occupation_inverse": occupation_inverse,
            "marginalRateFunctions": marginal_rates,
            "rateFunctions": local_rates,
            "bins": [x_centers, y_centers],
            "spikePositions": spike_positions_all,
            "mutualInfo": mutual_info_all,
            "tuningCurvesXR": smoothed_tc_xr,
            "diagnostics": {
                "config": self.config,
                "nTetrodes": n_tetrodes,
                "backend": "pynapple",
                "grid_scale": grid_scale,
            },
        }

        if save:
            with open(filepath, "wb") as f:
                pickle.dump(bayesMatrices, f, pickle.HIGHEST_PROTOCOL)
            self.logger.info("Bayesian matrices saved successfully.")

        self.logger.info("Pynapple Bayesian training completed successfully.")
        return bayesMatrices

    def _try_load_bayes_matrices(
        self, filepath: str, filename: str, redo: bool, load_last_bayes: bool
    ) -> Optional[Dict]:
        """Attempts to load existing Bayesian matrices from local or fallback locations."""
        if redo:
            self.logger.info("Redundant training requested, skipping load.")
            return None

        if os.path.exists(filepath):
            with open(filepath, "rb") as f:
                matrices = pickle.load(f)
            if matrices is None or matrices["occupation"].shape != (
                self.GRID_H,
                self.GRID_W,
            ):
                self.logger.warning(
                    f"Loaded matrices invalid or shape mismatch. Expected {(self.GRID_H, self.GRID_W)}."
                )
                return None
            self.logger.info("Loaded existing Bayesian matrices.")
            return matrices

        if load_last_bayes or self.config.extra_kwargs.get("load_last_bayes", False):
            fallback_path = os.path.join(
                self.projectPath.experimentPath, "..", "last_bayes", "results", filename
            )
            if os.path.exists(fallback_path):
                with open(fallback_path, "rb") as f:
                    matrices = pickle.load(f)
                if matrices is not None and matrices["occupation"].shape == (
                    self.GRID_H,
                    self.GRID_W,
                ):
                    self.logger.info(
                        f"Loaded Bayesian matrices from fallback: {fallback_path}."
                    )
                    with open(filepath, "wb") as f:
                        pickle.dump(matrices, f, pickle.HIGHEST_PROTOCOL)
                    return matrices

        return None

    def train_order_by_pos(self, behaviorData: Dict, l_function, **kwargs) -> Dict:
        """Train the model and order the clusters by their preferred linear position."""
        onTheFlyCorrection = kwargs.get("onTheFlyCorrection", False)
        is_predicted = kwargs.get("is_predicted", False)
        winMS = kwargs.get("winMS")
        redo = kwargs.get("redo", False)
        load_last_bayes = kwargs.get("load_last_bayes", False)

        filepath = self._get_training_filepath(is_predicted, winMS)
        filename = os.path.basename(filepath)

        try:
            behaviorData["Positions"] = behaviorData["Positions"][:, : self.feature_dim]
        except KeyError:
            behaviorData["Positions"] = behaviorData["old_positions"][
                :, : self.feature_dim
            ]

        self._save_training_data(behaviorData)

        bayesMatrices = kwargs.pop("bayesMatrices", None)
        if bayesMatrices is None:
            bayesMatrices = self._try_load_bayes_matrices(
                filepath, filename, redo, load_last_bayes
            )

        if bayesMatrices is not None and "orderedLinearPlaceFields" in bayesMatrices:
            if not is_predicted:
                self.linearPreferredPos = bayesMatrices["linearPreferredPos"]
                self.linearPosArgSort = bayesMatrices["linearPosArgSort"]
                self.orderedPlaceFields = bayesMatrices["orderedPlaceFields"]
                self.orderedLinearPlaceFields = bayesMatrices[
                    "orderedLinearPlaceFields"
                ]
                self.logger.info("Using pre-existing linear ordering of neurons.")
            else:
                self.predicted_linearPreferredPos = bayesMatrices["linearPreferredPos"]
                self.predicted_linearPosArgSort = bayesMatrices["linearPosArgSort"]
                self.predicted_orderedPlaceFields = bayesMatrices["orderedPlaceFields"]
                self.predicted_orderedLinearPlaceFields = bayesMatrices[
                    "orderedLinearPlaceFields"
                ]
                self.logger.info(
                    "Using pre-existing linear ordering of neurons for predicted data."
                )
            return bayesMatrices

        if bayesMatrices is None:
            self.logger.info("Training and ordering neurons by position preference...")
            bayesMatrices = self.train(
                behaviorData,
                onTheFlyCorrection=onTheFlyCorrection,
                save=kwargs.pop("save", True),
                **kwargs,
            )

        self.logger.info("Computing linear tuning curves for ordering...")
        linear_place_fields, bin_edges = self.calculate_linear_tuning_curve(
            l_function, behaviorData, **kwargs
        )

        self._determine_neuron_ordering(
            bayesMatrices, linear_place_fields, bin_edges, **kwargs
        )

        if kwargs.get("save", True):
            self._save_ordered_matrices(bayesMatrices, filepath, **kwargs)

        return bayesMatrices

    def _determine_neuron_ordering(
        self,
        bayesMatrices: Dict,
        linear_place_fields: List,
        bin_edges: np.ndarray,
        **kwargs,
    ) -> None:
        """Determines neuron ordering based on linear preferred positions."""
        is_predicted = kwargs.get("is_predicted", False)
        preferred_linear_positions, sort_indices = self._get_preferred_positions(
            linear_place_fields, bin_edges
        )
        place_fields = [
            rf for tetrode_rf in bayesMatrices["rateFunctions"] for rf in tetrode_rf
        ]

        if not is_predicted:
            self.linearPosArgSort = sort_indices
            self.linearPreferredPos = preferred_linear_positions[self.linearPosArgSort]
            self.placeFields = np.array(place_fields)
            self.linearPlaceFields = np.array(linear_place_fields)
            self.orderedPlaceFields = self.placeFields[self.linearPosArgSort]
            self.orderedLinearPlaceFields = self.linearPlaceFields[
                self.linearPosArgSort
            ]
        else:
            self.predicted_linearPosArgSort = sort_indices
            self.predicted_linearPreferredPos = preferred_linear_positions[
                self.predicted_linearPosArgSort
            ]
            self.predicted_placeFields = np.array(place_fields)
            self.predicted_linearPlaceFields = np.array(linear_place_fields)
            self.predicted_orderedPlaceFields = self.predicted_placeFields[
                self.predicted_linearPosArgSort
            ]
            self.predicted_orderedLinearPlaceFields = self.predicted_linearPlaceFields[
                self.predicted_linearPosArgSort
            ]

        self.logger.info(f"Ordered {len(sort_indices)} neurons by linear tuning curve.")

    def _save_ordered_matrices(
        self, bayesMatrices: Dict, filepath: str, **kwargs
    ) -> None:
        """Saves ordering information into the Bayesian matrices file."""
        is_predicted = kwargs.get("is_predicted", False)
        bayesMatrices.update(
            {
                "linearPosArgSort": self.linearPosArgSort
                if not is_predicted
                else self.predicted_linearPosArgSort,
                "linearPreferredPos": self.linearPreferredPos
                if not is_predicted
                else self.predicted_linearPreferredPos,
                "orderedPlaceFields": self.orderedPlaceFields
                if not is_predicted
                else self.predicted_orderedPlaceFields,
                "orderedLinearPlaceFields": self.orderedLinearPlaceFields
                if not is_predicted
                else self.predicted_orderedLinearPlaceFields,
                "PlaceFields": self.placeFields
                if not is_predicted
                else self.predicted_placeFields,
                "LinearPlaceFields": self.linearPlaceFields
                if not is_predicted
                else self.predicted_linearPlaceFields,
            }
        )
        with open(filepath, "wb") as f:
            pickle.dump(bayesMatrices, f, pickle.HIGHEST_PROTOCOL)
        self.logger.info(f"Ordered matrices saved to {filepath}.")

    def _extract_preferred_positions(self, bayesMatrices: Dict) -> np.ndarray:
        """Extract preferred (x, y) positions from rate functions."""
        preferred_pos = []
        for rate_group in bayesMatrices["rateFunctions"]:
            for rate_function in rate_group:
                max_pos_idx = np.unravel_index(
                    np.argmax(rate_function), rate_function.shape
                )
                preferred_pos.append(
                    [
                        bayesMatrices["bins"][0][max_pos_idx[1]],
                        bayesMatrices["bins"][1][max_pos_idx[0]],
                    ]
                )
        return np.array(preferred_pos)

    def _compute_mutual_info(
        self,
        rate_function: np.ndarray,
        occupation: np.ndarray,
        mutual_info_method: str = "skaggs",
        n_rate_bins: int = 5,
        **kwargs,
    ) -> float:
        """Compute spatial mutual information between firing rate and position."""
        valid_mask = (rate_function > 0) & (occupation > 0)
        if not np.any(valid_mask):
            return 0.0

        mean_rate = float(np.sum(occupation[valid_mask] * rate_function[valid_mask]))
        if mean_rate <= 0:
            return 0.0

        method = mutual_info_method.lower()
        if method in ("skaggs", "i_spike"):
            mi = np.sum(
                occupation[valid_mask]
                * (rate_function[valid_mask] / mean_rate)
                * np.log2(rate_function[valid_mask] / mean_rate)
            )
        elif method == "i_sec":
            mi = np.sum(
                occupation[valid_mask]
                * rate_function[valid_mask]
                * np.log2(rate_function[valid_mask] / mean_rate)
            )
        elif method == "shannon":
            rate_flat = rate_function[valid_mask]
            rate_bins = np.linspace(
                np.min(rate_flat), np.max(rate_flat), n_rate_bins + 1
            )
            rate_digitized = np.clip(
                np.digitize(rate_flat, rate_bins) - 1, 0, n_rate_bins - 1
            )
            joint_hist, _, _ = np.histogram2d(
                np.arange(len(rate_flat)),
                rate_digitized,
                bins=[len(rate_flat), n_rate_bins],
            )
            p_ij = joint_hist / np.sum(joint_hist)
            p_i = np.sum(p_ij, axis=1, keepdims=True)
            p_j = np.sum(p_ij, axis=0, keepdims=True)
            mask = p_ij > 0
            mi = np.sum(p_ij[mask] * np.log2(p_ij[mask] / (p_i @ p_j)[mask]))
        else:
            raise ValueError(f"Unknown method {mutual_info_method}")

        return float(mi)

    # ------------------------------------------------------------------
    # Scalable Pynapple Bayesian Decoding
    # ------------------------------------------------------------------

    def _build_contiguous_decode_intervals(
        self, time_steps: np.ndarray, window_size: float
    ) -> nap.IntervalSet:
        """Group prediction timestamps into contiguous intervals to skip inter-epoch dead time."""
        t = np.asarray(time_steps, dtype=np.float64).reshape(-1)
        if t.size == 0:
            return nap.IntervalSet(start=[], end=[])

        dt = float(np.nanmedian(np.diff(t))) if t.size > 1 else window_size
        if not np.isfinite(dt) or dt <= 0:
            dt = window_size
        gap_threshold = max(2.0 * window_size, 2.0 * dt, 0.25)

        breaks = np.where(np.diff(t) > gap_threshold)[0]
        starts_idx = np.concatenate([[0], breaks + 1])
        ends_idx = np.concatenate([breaks, [len(t) - 1]])

        starts = t[starts_idx]
        ends = t[ends_idx] + max(dt, window_size)
        return nap.IntervalSet(start=starts, end=ends)

    def _split_interval_set_into_chunks(
        self, iset: nap.IntervalSet, step_size: float, chunk_size_bins: int
    ) -> List[nap.IntervalSet]:
        """Split a nap.IntervalSet into bounded chunks of <= chunk_size_bins."""
        max_duration = max(step_size * chunk_size_bins, step_size * 10)
        chunks = []
        for idx in range(len(iset)):
            s = float(iset.start[idx])
            e = float(iset.end[idx])
            curr = s
            while curr < e - 1e-9:
                nxt = min(curr + max_duration, e)
                if nxt > curr:
                    chunks.append(nap.IntervalSet(start=[curr], end=[nxt]))
                curr = nxt
        return chunks

    def _get_window_bounds(
        self, timestamps: np.ndarray, window_size: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convert `timeStepPred` (`timeNN`) into exact [start, stop) bounds of full width
        `window_size` and return (starts, stops, target_gt_times).
        - anchor='center': [t - 0.5*W, t + 0.5*W) -> matches Julia `mean_time` (full width W),
          with ground-truth target at the window end `t + 0.5*W` (`pos_id_last`).
        - anchor='start':  [t, t + W)
        - anchor='end':    [t - W, t)
        """
        t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        anchor = getattr(self.config, "window_anchor", "center")
        if anchor == "center":
            starts = t - 0.5 * window_size
            stops = t + 0.5 * window_size
            gt_times = stops
        elif anchor == "end":
            starts = t - window_size
            stops = t
            gt_times = t
        else:  # "start"
            starts = t
            stops = t + window_size
            gt_times = starts + 0.5 * window_size
        return starts, stops, gt_times

    def _count_spikes_exact_windows(
        self, timestamps: np.ndarray, window_size: float
    ) -> np.ndarray:
        """
        Count spikes per unit in exact intervals of full width `window_size`
        anchored according to `self.config.window_anchor`.
        """
        starts, stops, _ = self._get_window_bounds(timestamps, window_size)
        n_win = len(starts)

        total_units = sum(lbl.shape[1] for lbl in self.clusterData["Spike_labels"])
        counts = np.zeros((n_win, total_units), dtype=np.float64)

        col_offset = 0
        for st_arr, lbl_arr in zip(
            self.clusterData["Spike_times"], self.clusterData["Spike_labels"]
        ):
            st = np.asarray(st_arr, dtype=np.float64).reshape(-1)
            lbl = np.asarray(lbl_arr, dtype=np.float64)
            n_clusters = lbl.shape[1]

            if st.size > 0 and n_clusters > 0:
                order = np.argsort(st)
                st_sorted = st[order]
                lbl_sorted = lbl[order]

                cum_lbl = np.vstack(
                    [
                        np.zeros((1, n_clusters), dtype=np.float64),
                        np.cumsum(lbl_sorted, axis=0),
                    ]
                )
                left_idx = np.searchsorted(st_sorted, starts, side="left")
                right_idx = np.maximum(
                    left_idx, np.searchsorted(st_sorted, stops, side="left")
                )
                counts[:, col_offset : col_offset + n_clusters] = (
                    cum_lbl[right_idx] - cum_lbl[left_idx]
                )

            col_offset += n_clusters

        return counts

    def _decode_with_pynapple_chunked(
        self,
        bayesMatrices: Dict,
        timeStepPred: np.ndarray,
        windowSize: float,
        save_posteriors: bool = True,
    ) -> Dict:
        """
        Run Pynapple's `decode_bayes` in bounded memory chunks.
        When `exact_window_alignment=True`, each decoded frame k uses the exact
        spike counts in [timeStepPred[k], timeStepPred[k] + windowSize) with zero
        future-spike leakage or boxcar smoothing.
        """
        t_pred = np.asarray(timeStepPred, dtype=np.float64).reshape(-1)
        n_pred = len(t_pred)

        allowed_mask = self.get_allowed_mask(use_tensorflow=False).astype(np.float64)
        n_allowed = max(float(np.sum(allowed_mask)), 1.0)
        uniform_allowed = allowed_mask / n_allowed

        x_centers = np.asarray(bayesMatrices["bins"][0], dtype=np.float64)
        y_centers = np.asarray(bayesMatrices["bins"][1], dtype=np.float64)
        x_grid_2d, y_grid_2d = np.meshgrid(x_centers, y_centers, indexing="xy")
        tc_xr = self._build_xarray_tuning_curves(bayesMatrices, allowed_mask)

        if n_pred == 0:
            return {
                "positions": np.empty((0, 2), dtype=np.float64),
                "confidence": np.empty(0, dtype=np.float64),
                "n_nan_fixed": 0,
            }

        decoded_pos_list = []
        decoded_conf_list = []
        decoded_entropy_list = []
        decoded_maps_list = []
        n_nan_fixed = 0

        if self.config.exact_window_alignment:
            chunk_size = max(1, int(self.config.chunk_size_bins))
            for start_i in range(0, n_pred, chunk_size):
                end_i = min(start_i + chunk_size, n_pred)
                t_chunk = t_pred[start_i:end_i]
                t_centers = t_chunk + 0.5 * windowSize

                # Exact spike counts in [t_k, t_k + windowSize)
                exact_counts = self._count_spikes_exact_windows(t_chunk, windowSize)
                chunk_iset = nap.IntervalSet(
                    start=[float(t_centers[0]) - 1e-4],
                    end=[float(t_centers[-1]) + 1e-4],
                )
                count_tsdframe = nap.TsdFrame(
                    t=t_centers,
                    d=exact_counts,
                    columns=list(range(exact_counts.shape[1])),
                    time_support=chunk_iset,
                )

                _, proba_tsd = nap.decode_bayes(
                    tuning_curves=tc_xr,
                    data=count_tsdframe,
                    epochs=chunk_iset,
                    bin_size=windowSize,
                    sliding_window_size=None,
                    uniform_prior=self.config.uniform_prior,
                )

                raw_probs = np.asarray(proba_tsd, dtype=np.float64)
                if raw_probs.ndim == 2:
                    raw_probs = raw_probs.reshape(-1, self.GRID_W, self.GRID_H)
                probs_hw = np.swapaxes(raw_probs, 1, 2)  # (n_chunk, GRID_H, GRID_W)

                probs_hw = np.nan_to_num(probs_hw, nan=0.0, posinf=0.0, neginf=0.0)
                probs_hw *= allowed_mask[None, :, :]
                sums = np.sum(probs_hw, axis=(1, 2), keepdims=True)

                bad_bins = (sums[:, 0, 0] <= 1e-12) | (~np.isfinite(sums[:, 0, 0]))
                if np.any(bad_bins):
                    n_nan_fixed += int(np.sum(bad_bins))
                    probs_hw[bad_bins] = uniform_allowed[None, :, :]
                    sums[bad_bins] = 1.0
                probs_hw /= sums

                chunk_conf = np.max(probs_hw, axis=(1, 2))
                probs_flat = probs_hw.reshape(len(probs_hw), -1)
                h_ent = -np.sum(probs_flat * np.log(probs_flat + 1e-12), axis=1)
                chunk_hn = h_ent / np.log(n_allowed + 1e-12)

                flat_argmax = np.argmax(probs_flat, axis=1)
                iy, ix = np.unravel_index(flat_argmax, (self.GRID_H, self.GRID_W))
                if self.config.decoding_mode == "argmax":
                    chunk_pos = np.column_stack([x_centers[ix], y_centers[iy]])
                else:
                    pred_x = np.sum(probs_hw * x_grid_2d[None, :, :], axis=(1, 2))
                    pred_y = np.sum(probs_hw * y_grid_2d[None, :, :], axis=(1, 2))
                    chunk_pos = np.column_stack([pred_x, pred_y])

                decoded_pos_list.append(chunk_pos)
                decoded_conf_list.append(chunk_conf)
                decoded_entropy_list.append(chunk_hn)
                if save_posteriors:
                    decoded_maps_list.append(probs_hw.astype(np.float32))

            result = {
                "positions": np.concatenate(decoded_pos_list, axis=0),
                "confidence": np.concatenate(decoded_conf_list, axis=0),
                "n_nan_fixed": n_nan_fixed,
            }
            if save_posteriors and decoded_maps_list:
                result["posterior_maps"] = np.concatenate(decoded_maps_list, axis=0)
                result["entropy"] = np.concatenate(decoded_entropy_list, axis=0)
            return result

    def test_as_NN(
        self,
        behaviorData: Dict,
        bayesMatrices: Dict,
        timeStepPred: np.ndarray,
        windowSizeMS: float = 36,
        windowSizeDecoder: Optional[float] = None,
        useTrain: bool = False,
        useTest: bool = True,
        sleepEpochs: List = [],
        l_function=None,
        cross_validate: bool = False,
        cv_folds: int = 5,
        save_posteriors: bool = False,
        save_as_pickle: bool = True,
        sleepName: str = "Sleep",
        **kwargs,
    ) -> Dict:
        """
        Decode trajectories using Pynapple's Bayesian decoder with full retro-compatibility.
        """
        windowSize = windowSizeMS / 1000.0
        self.logger.info(
            f"Starting Pynapple Bayesian decoding with {windowSizeMS}ms windows"
        )
        isSleep = len(sleepEpochs) > 0

        t_pred = np.asarray(timeStepPred, dtype=np.float64).reshape(-1)
        if not isSleep and self.config.filter_test_by_speed:
            pos_times = np.asarray(behaviorData["positionTime"][:, 0], dtype=np.float64)
            speed_mask = (
                np.asarray(behaviorData["Times"]["speedFilter"]).astype(bool).flatten()
            )
            nearest = np.clip(np.searchsorted(pos_times, t_pred), 0, len(pos_times) - 1)
            t_pred = t_pred[speed_mask[nearest]]

        processed_results = self._decode_with_pynapple_chunked(
            bayesMatrices=bayesMatrices,
            timeStepPred=t_pred,
            windowSize=windowSize,
            save_posteriors=save_posteriors,
        )

        if not isSleep:
            _, _, gt_times = self._get_window_bounds(t_pred, windowSize)
            featureTrue = self._get_ground_truth_positions(
                gt_times, behaviorData, useTrain, useTest
            )  # matching center of window exactly like NN
            performance_metrics = self._compute_detailed_performance(
                processed_results, featureTrue, l_function
            )

            cv_results = None
            if cross_validate:
                self.logger.info(f"Performing {cv_folds}-fold cross-validation...")
                cv_results = self._perform_cross_validation(
                    behaviorData,
                    bayesMatrices,
                    windowSizeMS,
                    l_function,
                    cv_folds,
                    useTrain,
                    useTest,
                    sleepEpochs,
                )

        outputResults = {
            "featurePred": processed_results["positions"],
            "proba": processed_results["confidence"],
            "times": t_pred,
            "speed_mask": behaviorData["Times"]["speedFilter"],
            "decoding_params": {
                "windowSizeMS": windowSizeMS,
                "useTrain": useTrain,
                "useTest": useTest,
                "n_time_steps": len(t_pred),
                "n_nan_fixed": processed_results.get("n_nan_fixed", 0),
                "backend": "pynapple",
                "uniform_prior": self.config.uniform_prior,
                "sliding_window_size": self.config.sliding_window_size,
            },
        }

        if not isSleep:
            outputResults.update(
                {
                    "featureTrue": featureTrue,
                    "posLoss": performance_metrics["posLoss"],
                    "performance": performance_metrics,
                }
            )
            if cv_results is not None:
                outputResults["cross_validation"] = cv_results

        if save_posteriors and "posterior_maps" in processed_results:
            outputResults["probaMaps"] = processed_results["posterior_maps"]
            outputResults["entropy"] = processed_results["entropy"]
            self._validate_posterior_maps(processed_results["posterior_maps"])

        if l_function is not None:
            outputResults = self._apply_linearization_transform(
                outputResults, l_function, isSleep=isSleep
            )

        # Create output folder
        if windowSizeDecoder is None:
            folderName = str(windowSizeMS)
            windowSizeDecoder = windowSizeMS
        else:
            folderName = (
                f"{str(windowSizeMS)}_by_{str(windowSizeDecoder)}"
                if windowSizeDecoder != windowSizeMS
                else str(windowSizeMS)
            )

        self.saveResults(
            outputResults,
            folderName=folderName,
            phase=kwargs.get("phase", self.phase),
            cross_validate=cross_validate,
            save_as_pickle=save_as_pickle,
            sleepName=sleepName,
            sleep=isSleep,
            folderResult=kwargs.pop("folderResult", None),
        )

        self._log_decoding_summary(outputResults)
        if kwargs.get("update_last_bayes_symlink", True):
            self._update_last_bayes_symlink()

        return outputResults

    def test_sleep_as_NN(
        self,
        behaviorData: Dict,
        bayesMatrices: Dict,
        windowSizeMS: float = 36,
        windowSizeDecoder: Optional[float] = None,
        sleepEpochs: List = [],
        l_function=None,
        save_posteriors: bool = False,
        save_as_pickle: bool = True,
        sleepNameList: List = [],
        **kwargs,
    ) -> Dict:
        """Decode sleep sessions using chunked Pynapple Bayesian decoding."""
        if not sleepNameList:
            sleepNameList = behaviorData["Times"]["sleepNames"]
            sleepEpochs = behaviorData["Times"]["sleepEpochs"]

        self.logger.info(
            f"Starting Pynapple Bayesian decoding of Sleep Sessions with {windowSizeMS}ms windows"
        )

        for idsleep, sleepName in enumerate(sleepNameList):
            start_entry = sleepEpochs[2 * idsleep]
            stop_entry = sleepEpochs[2 * idsleep + 1]
            timeSleepStart = (
                float(start_entry[0])
                if isinstance(start_entry, (list, np.ndarray))
                else float(start_entry)
            )
            timeSleepStop = (
                float(stop_entry[0])
                if isinstance(stop_entry, (list, np.ndarray))
                else float(stop_entry)
            )
            sleep_epoch = [timeSleepStart, timeSleepStop]
            timeStepPred = behaviorData["positionTime"][
                inEpochs(behaviorData["positionTime"][:, 0], sleep_epoch)
            ]
            self.logger.info(
                f"Sleep epoch {idsleep + 1}/{len(sleepNameList)}: {sleepName} "
                f"from {timeSleepStart} to {timeSleepStop}"
            )
            output_res = self.test_as_NN(
                behaviorData=behaviorData,
                bayesMatrices=bayesMatrices,
                timeStepPred=timeStepPred,
                windowSizeMS=windowSizeMS,
                windowSizeDecoder=windowSizeDecoder,
                sleepEpochs=sleep_epoch,
                l_function=l_function,
                save_posteriors=save_posteriors,
                save_as_pickle=save_as_pickle,
                sleepName=sleepName,
                **kwargs,
            )
        return output_res

    def sleep_decoding(
        self,
        behaviorData: Dict,
        bayesMatrices: Dict,
        windowSizeMS: float = 36,
        l_function=None,
        save_as_pickle: bool = False,
    ) -> Dict:
        """Retro-compatible sleep decoding wrapper returning per-sleep-session dicts."""
        windowSize = windowSizeMS / 1000.0
        inferResultsDic = {}

        for idsleep, sleepName in enumerate(behaviorData["Times"]["sleepNames"]):
            epoch_slice = behaviorData["Times"]["sleepEpochs"][
                2 * idsleep : 2 * idsleep + 2
            ]
            timeStepPred = behaviorData["positionTime"][
                inEpochs(behaviorData["positionTime"][:, 0], epoch_slice)
            ]
            t_pred = np.asarray(timeStepPred, dtype=np.float64).reshape(-1)

            processed = self._decode_with_pynapple_chunked(
                bayesMatrices=bayesMatrices,
                timeStepPred=t_pred,
                windowSize=windowSize,
                save_posteriors=False,
            )

            inferResultsDic[sleepName] = {
                "featurePred": processed["positions"],
                "proba": processed["confidence"],
                "times": timeStepPred,
                "speed_mask": behaviorData["Times"]["speedFilter"],
            }

            if l_function is not None:
                projPredPos, linearPred = l_function(processed["positions"])
                inferResultsDic[sleepName]["projPred"] = projPredPos
                inferResultsDic[sleepName]["linearPred"] = linearPred

        for key, val in inferResultsDic.items():
            self.saveResults(
                val,
                folderName=windowSizeMS,
                sleep=True,
                sleepName=key,
                save_as_pickle=save_as_pickle,
            )
        return inferResultsDic

    def test_legacy(
        self,
        bayesMatrices: Dict = None,
        behaviorData: Dict = None,
        windowSizeMS: int = 36,
        useTrain: bool = False,
        useTest: bool = True,
        timeStepPred=None,
        all_poisson=None,
        clusters=None,
        clusters_time=None,
        log_rf=None,
        occupancy=None,
        return_full_posteriors=False,
        spatial_shape=None,
    ):
        """Retro-compatible wrapper routing legacy decoding calls to Pynapple."""
        windowSize = windowSizeMS / 1000.0

        if bayesMatrices is None and log_rf is not None:
            rate_functions = [
                [np.exp(c_log_rf) for c_log_rf in tet_log_rf] for tet_log_rf in log_rf
            ]
            _, _, x_centers, y_centers = self._get_grid_edges_and_centers()
            bayesMatrices = {
                "rateFunctions": rate_functions,
                "bins": [x_centers, y_centers],
            }

        if timeStepPred is None and behaviorData is not None:
            epoch_mask = get_epochs_mask(
                times=behaviorData["positionTime"][:, 0],
                behaviorData=behaviorData,
                useTrain=useTrain,
                useTest=useTest,
            )
            timeStepPred = behaviorData["positionTime"][epoch_mask, 0]

        t_pred = np.asarray(timeStepPred, dtype=np.float64).reshape(-1)
        processed = self._decode_with_pynapple_chunked(
            bayesMatrices=bayesMatrices,
            timeStepPred=t_pred,
            windowSize=windowSize,
            save_posteriors=True,
        )

        probs = processed["posterior_maps"]
        flat_argmax = np.argmax(probs.reshape(len(probs), -1), axis=1)
        max_probs = processed["confidence"]

        if bayesMatrices is None or behaviorData is None:
            if return_full_posteriors:
                if spatial_shape is not None:
                    probs = probs.reshape(len(probs), *spatial_shape)
                return (max_probs, flat_argmax, probs)
            return (max_probs, flat_argmax)

        featureTrue = self._get_ground_truth_positions(
            t_pred, behaviorData, useTrain, useTest
        )
        inferResults = np.column_stack([processed["positions"], max_probs])
        return {
            "inferring": inferResults,
            "pos": featureTrue,
            "featureTrue": featureTrue,
            "probaMaps": list(probs),
            "times": t_pred,
            "featurePred": processed["positions"],
            "proba": max_probs,
            "speed_mask": behaviorData["Times"]["speedFilter"],
        }

    # ------------------------------------------------------------------
    # Ground Truth, Metrics, Cross-Validation & 1D Linear Tuning Curves
    # ------------------------------------------------------------------

    def _get_ground_truth_positions(
        self,
        timeStepPred: np.ndarray,
        behaviorData: Dict,
        useTrain: bool,
        useTest: bool = True,
    ) -> np.ndarray:
        """Vectorized nearest-neighbor ground truth position lookup."""
        pos_times_all = np.asarray(behaviorData["positionTime"][:, 0], dtype=np.float64)
        if useTrain or useTest:
            epochMask = get_epochs_mask(
                times=pos_times_all,
                behaviorData=behaviorData,
                useTrain=useTrain,
                useTest=useTest,
            )
            real_positions = self._extract_positions_array(behaviorData)[epochMask]
            real_times = pos_times_all[epochMask]
        else:
            real_positions = self._extract_positions_array(behaviorData)
            real_times = pos_times_all

        t_pred = np.asarray(timeStepPred, dtype=np.float64).reshape(-1)
        idx_right = np.clip(np.searchsorted(real_times, t_pred), 0, len(real_times) - 1)
        idx_left = np.clip(idx_right - 1, 0, len(real_times) - 1)
        choose_left = np.abs(real_times[idx_left] - t_pred) <= np.abs(
            real_times[idx_right] - t_pred
        )
        nearest_idx = np.where(choose_left, idx_left, idx_right)
        return real_positions[nearest_idx, : self.feature_dim]

    def _compute_detailed_performance(
        self, processed_results: Dict, featureTrue: np.ndarray, l_function=None
    ) -> Dict:
        """Compute comprehensive spatial and confidence-binned performance metrics."""
        featurePred = processed_results["positions"].reshape(-1, 2)
        confidences = processed_results["confidence"].reshape(-1)

        position_errors = np.linalg.norm(featurePred - featureTrue, axis=1)
        num_nans = int(np.sum(np.isnan(position_errors)))

        metrics = {
            "posLoss": position_errors,
            "n_nan_skipped": num_nans,
            "mean_error": float(np.nanmean(position_errors)),
            "median_error": float(np.nanmedian(position_errors)),
            "std_error": float(np.nanstd(position_errors)),
            "rmse": float(np.sqrt(np.nanmean(position_errors**2))),
            "max_error": float(np.nanmax(position_errors)),
            "min_error": float(np.nanmin(position_errors)),
            "error_percentiles": {
                "25th": float(np.nanpercentile(position_errors, 25)),
                "75th": float(np.nanpercentile(position_errors, 75)),
                "90th": float(np.nanpercentile(position_errors, 90)),
                "95th": float(np.nanpercentile(position_errors, 95)),
                "99th": float(np.nanpercentile(position_errors, 99)),
            },
            "mean_confidence": float(np.mean(confidences)),
            "median_confidence": float(np.median(confidences)),
            "std_confidence": float(np.std(confidences)),
            "confidence_error_correlation": float(
                np.corrcoef(confidences, position_errors)[0, 1]
            )
            if len(confidences) > 1
            else np.nan,
            "binned_performance": self._analyze_binned_performance(
                position_errors, confidences
            ),
        }

        if l_function is not None:
            metrics["linear_track"] = self._compute_linear_performance(
                featurePred, featureTrue, l_function
            )

        return metrics

    def _analyze_binned_performance(
        self, position_errors: np.ndarray, confidences: np.ndarray
    ) -> Dict:
        """Analyze decoding error across confidence quantiles."""
        conf_bins = np.percentile(confidences, [0, 25, 50, 75, 90, 100])
        binned_errors = []
        n_samples = []

        for i in range(len(conf_bins) - 1):
            if i == len(conf_bins) - 2:
                mask = (confidences >= conf_bins[i]) & (confidences <= conf_bins[i + 1])
            else:
                mask = (confidences >= conf_bins[i]) & (confidences < conf_bins[i + 1])
            n_samples.append(int(np.sum(mask)))
            binned_errors.append(
                float(np.mean(position_errors[mask])) if np.any(mask) else np.nan
            )

        return {
            "confidence_bins": conf_bins,
            "mean_errors_per_bin": binned_errors,
            "n_samples_per_bin": n_samples,
        }

    def _compute_linear_performance(
        self, featurePred: np.ndarray, featureTrue: np.ndarray, l_function
    ) -> Dict:
        """Compute 1D linearized track performance metrics."""
        try:
            _, linear_pred = l_function(featurePred)
            _, linearTrue = l_function(featureTrue)
            linear_errors = np.abs(linear_pred - linearTrue)
            return {
                "n_nan_skipped": int(np.sum(np.isnan(linear_errors))),
                "mean_error": float(np.nanmean(linear_errors)),
                "median_error": float(np.nanmedian(linear_errors)),
                "std_error": float(np.nanstd(linear_errors)),
                "rmse": float(np.sqrt(np.nanmean(linear_errors**2))),
                "correlation": float(np.corrcoef(linear_pred, linearTrue)[0, 1]),
            }
        except Exception as e:
            self.logger.warning(f"Linear performance computation failed: {e}")
            return {"error": str(e)}

    def _perform_cross_validation(
        self,
        behaviorData: Dict,
        bayesMatrices: Dict,
        windowSizeMS: float,
        l_function,
        cv_folds: int,
        useTrain: bool,
        useTest: bool,
        sleepEpochs: List,
    ) -> Dict:
        """Perform k-fold temporal cross-validation of the Pynapple decoder."""
        if useTrain or len(sleepEpochs) > 0:
            return {"error": "CV not available for train/sleep epochs"}

        try:
            test_epochs = behaviorData["Times"]["testEpochs"]
            if len(test_epochs) == 0:
                return {"error": "No test epochs available for cross-validation"}

            fold_epochs = self._create_temporal_folds(test_epochs, cv_folds)
            cv_results = {
                "fold_errors": [],
                "fold_confidences": [],
                "fold_correlations": [],
                "fold_linear_errors": [],
                "fold_details": [],
            }

            for fold in range(cv_folds):
                self.logger.info(f"Processing fold {fold + 1}/{cv_folds}")
                try:
                    train_epochs_cv = []
                    val_epochs_cv = []
                    for f_idx, fold_epoch in enumerate(fold_epochs):
                        if f_idx == fold:
                            val_epochs_cv.extend(fold_epoch)
                        else:
                            train_epochs_cv.extend(fold_epoch)

                    if len(train_epochs_cv) == 0 or len(val_epochs_cv) == 0:
                        continue

                    fold_behavior_data = behaviorData.copy()
                    fold_behavior_data["Times"] = behaviorData["Times"].copy()
                    fold_behavior_data["Times"]["trainEpochs"] = train_epochs_cv
                    fold_behavior_data["Times"]["testEpochs"] = val_epochs_cv

                    fold_bayes_matrices = self.train(
                        fold_behavior_data, onTheFlyCorrection=False, save=False
                    )

                    val_times = []
                    val_pairs = np.asarray(val_epochs_cv, dtype=np.float64).reshape(
                        -1, 2
                    )
                    for start_t, stop_t in val_pairs:
                        epoch_duration = stop_t - start_t
                        n_steps = int(epoch_duration / (windowSizeMS / 1000.0))
                        if n_steps > 0:
                            val_times.extend(
                                np.linspace(
                                    start_t, stop_t - windowSizeMS / 1000.0, n_steps
                                )
                            )

                    if len(val_times) == 0:
                        continue

                    val_times = np.array(val_times)
                    fold_results = self.test_as_NN(
                        fold_behavior_data,
                        fold_bayes_matrices,
                        val_times,
                        windowSizeMS=windowSizeMS,
                        useTrain=False,
                        useTest=useTest,
                        sleepEpochs=[],
                        l_function=l_function,
                        cross_validate=False,
                        save_posteriors=False,
                        save_as_pickle=False,
                        update_last_bayes_symlink=False,
                    )

                    fold_perf = fold_results["performance"]
                    cv_results["fold_errors"].append(fold_perf["mean_error"])
                    cv_results["fold_confidences"].append(fold_perf["mean_confidence"])

                    pred_pos = fold_results["featurePred"]
                    true_pos = fold_results["featureTrue"]
                    if len(pred_pos) > 1 and len(true_pos) > 1:
                        corr_x = np.corrcoef(pred_pos[:, 0], true_pos[:, 0])[0, 1]
                        corr_y = np.corrcoef(pred_pos[:, 1], true_pos[:, 1])[0, 1]
                        mean_corr = (
                            float(np.mean([corr_x, corr_y]))
                            if not np.isnan([corr_x, corr_y]).any()
                            else 0.0
                        )
                        cv_results["fold_correlations"].append(mean_corr)
                    else:
                        cv_results["fold_correlations"].append(0.0)

                    if (
                        "linear_track" in fold_perf
                        and "mean_error" in fold_perf["linear_track"]
                    ):
                        cv_results["fold_linear_errors"].append(
                            fold_perf["linear_track"]["mean_error"]
                        )
                    else:
                        cv_results["fold_linear_errors"].append(np.nan)

                    cv_results["fold_details"].append(
                        {
                            "fold": fold + 1,
                            "train_epochs": len(train_epochs_cv),
                            "val_epochs": len(val_epochs_cv),
                            "n_val_points": len(val_times),
                            "performance": fold_perf,
                        }
                    )
                except Exception as e:
                    self.logger.error(f"Fold {fold + 1} failed: {e}")
                    cv_results["fold_errors"].append(np.nan)
                    cv_results["fold_confidences"].append(np.nan)
                    cv_results["fold_correlations"].append(np.nan)
                    cv_results["fold_linear_errors"].append(np.nan)

            valid_errors = [e for e in cv_results["fold_errors"] if not np.isnan(e)]
            valid_conf = [c for c in cv_results["fold_confidences"] if not np.isnan(c)]
            valid_corr = [r for r in cv_results["fold_correlations"] if not np.isnan(r)]

            if len(valid_errors) > 0:
                cv_summary = {
                    "mean_cv_error": float(np.mean(valid_errors)),
                    "std_cv_error": float(np.std(valid_errors)),
                    "median_cv_error": float(np.median(valid_errors)),
                    "min_cv_error": float(np.min(valid_errors)),
                    "max_cv_error": float(np.max(valid_errors)),
                    "mean_cv_confidence": float(np.mean(valid_conf))
                    if valid_conf
                    else np.nan,
                    "mean_cv_correlation": float(np.mean(valid_corr))
                    if valid_corr
                    else np.nan,
                    "successful_folds": len(valid_errors),
                    "total_folds": cv_folds,
                    "fold_success_rate": len(valid_errors) / cv_folds,
                }
                valid_linear = [
                    e for e in cv_results["fold_linear_errors"] if not np.isnan(e)
                ]
                if valid_linear:
                    cv_summary["mean_cv_linear_error"] = float(np.mean(valid_linear))
                    cv_summary["std_cv_linear_error"] = float(np.std(valid_linear))
            else:
                cv_summary = {"error": "All folds failed"}

            cv_results.update(cv_summary)
            return cv_results
        except Exception as e:
            self.logger.error(f"Cross-validation failed: {e}")
            return {"error": str(e)}

    def _create_temporal_folds(self, test_epochs: List, cv_folds: int) -> List[List]:
        """Create temporal folds from test epochs."""
        arr = np.asarray(test_epochs, dtype=np.float64)
        if arr.ndim == 1:
            all_segments = [list(pair) for pair in arr.reshape(-1, 2)]
        else:
            all_segments = [list(seg) for seg in arr]

        all_segments.sort(key=lambda x: x[0])

        if len(all_segments) < cv_folds:
            fold_epochs = [[] for _ in range(cv_folds)]
            for i, segment in enumerate(all_segments):
                fold_epochs[i % cv_folds].append(segment)
            return fold_epochs

        total_duration = sum(seg[1] - seg[0] for seg in all_segments)
        target_duration = total_duration / cv_folds

        fold_epochs = [[] for _ in range(cv_folds)]
        current_fold = 0
        current_dur = 0.0

        for segment in all_segments:
            seg_dur = segment[1] - segment[0]
            if (
                current_dur + seg_dur > target_duration
                and current_fold < cv_folds - 1
                and len(fold_epochs[current_fold]) > 0
            ):
                current_fold += 1
                current_dur = 0.0
            fold_epochs[current_fold].append(segment)
            current_dur += seg_dur

        return fold_epochs

    def calculate_linear_tuning_curve(
        self,
        l_function,
        behaviorData: Dict,
        min_occ: int = 5,
        sampling_rate: Optional[float] = None,
        suffix: Optional[str] = None,
        **kwargs,
    ):
        """
        Calculate 1D linearized tuning curves using Pynapple `compute_tuning_curves`
        with optional speed filtering.
        """
        use_speed_filter = kwargs.get("use_speed_filter", True)
        normalize = kwargs.get("normalize", True)
        scaling_method = kwargs.get("scaling_method", "minmax")

        if suffix is not None and "_" not in suffix:
            suffix = "_" + suffix
        if kwargs.get("phase", None) is not None:
            if suffix is not None:
                assert suffix == f"_{kwargs['phase']}", (
                    "Suffix must match the specified phase in kwargs"
                )
            else:
                suffix = f"_{kwargs['phase']}"

        pos_times = np.asarray(behaviorData["positionTime"][:, 0], dtype=np.float64)

        if suffix is None:
            minTime = float(
                np.min(
                    np.concatenate(
                        (
                            behaviorData["Times"]["trainEpochs"],
                            behaviorData["Times"]["testEpochs"],
                        )
                    )
                )
            )
            maxTime = float(
                np.max(
                    np.concatenate(
                        (
                            behaviorData["Times"]["trainEpochs"],
                            behaviorData["Times"]["testEpochs"],
                        )
                    )
                )
            )
            epochForField = np.array([minTime, maxTime])
            timesMask = inEpochsMask(pos_times, epochForField).flatten()
        else:
            epoch_key = suffix.strip("_")
            if epoch_key == "training":
                epochForField = np.array(behaviorData["Times"]["trainEpochs"]).reshape(
                    -1, 2
                )
            elif epoch_key in behaviorData["Times"].get("SessionEpochs", {}):
                epochForField = np.array(
                    behaviorData["Times"]["SessionEpochs"][epoch_key]
                ).reshape(-1, 2)
            else:
                raise ValueError(f"Invalid suffix: {suffix}")
            timesMask = inEpochsMask(pos_times, epochForField).flatten()

        if use_speed_filter:
            speedMask = (
                np.asarray(behaviorData["Times"]["speedFilter"]).astype(bool).flatten()
            )
            totMask = np.logical_and(timesMask, speedMask)
        else:
            totMask = timesMask

        raw_pos = self._extract_positions_array(behaviorData)
        _, linearTraj = l_function(raw_pos[:, :2])
        linearTraj = np.asarray(linearTraj, dtype=np.float64).reshape(-1)

        valid_lin = totMask & (~np.isnan(linearTraj))
        if not np.any(valid_lin):
            raise ValueError("No valid linearized positions found for tuning curve.")

        linSpace = np.arange(
            float(np.nanmin(linearTraj[valid_lin])),
            float(np.nanmax(linearTraj[valid_lin])),
            step=0.01,
        )
        if len(linSpace) < 2:
            linSpace = np.linspace(
                float(np.nanmin(linearTraj[valid_lin])),
                float(np.nanmax(linearTraj[valid_lin])) + 0.02,
                3,
            )

        linear_iset = _mask_to_interval_set(
            pos_times, valid_lin, base_epochs=epochForField
        )
        clean_lin = np.where(np.isnan(linearTraj), 0.0, linearTraj)
        lin_tsd = nap.Tsd(t=pos_times, d=clean_lin)

        spike_group = self._build_spike_tsgroup()
        tc_1d_xr = nap.compute_tuning_curves(
            data=spike_group,
            features=lin_tsd,
            bins=[linSpace],
            epochs=linear_iset,
            feature_names=["lin"],
        )

        tc_1d_vals = np.nan_to_num(
            np.asarray(tc_1d_xr), nan=0.0, posinf=0.0, neginf=0.0
        )
        linearPlaceFields = []
        for unit_idx in range(tc_1d_vals.shape[0]):
            n_spikes_in_epoch = len(spike_group[unit_idx].restrict(linear_iset))
            if n_spikes_in_epoch > min_occ:
                smoothed = gaussian_filter1d(tc_1d_vals[unit_idx], sigma=2)
                linearPlaceFields.append(smoothed)
            else:
                linearPlaceFields.append(np.zeros(len(linSpace) - 1))

        if normalize:
            linearPlaceFields = np.array(linearPlaceFields)
            linearPlaceFields = self.normalize_tuning_curves(
                linearPlaceFields,
                method=scaling_method,
                return_cmap=kwargs.get("return_cmap", False),
            )

        return linearPlaceFields, linSpace

    def compute_firing_rate_with_bins(
        self, time_points=None, spike_matrix=None, mask=None, bin_size=None
    ):
        """Compute mean firing rates across neurons using time bins."""
        if time_points is None:
            time_points = self.spikeMatTimes
        if spike_matrix is None:
            spike_matrix = self.spikeMatLabels

        if mask is not None:
            spike_matrix = spike_matrix[:, mask]
            time_points = time_points[mask]
        time_points = np.asarray(time_points).reshape(-1)
        spike_matrix = np.asarray(spike_matrix, dtype=bool)

        if bin_size is None:
            bin_size = np.mean(np.diff(time_points))

        spike_counts = np.sum(spike_matrix, axis=0)
        n_bins = len(time_points)
        firing_rates = spike_counts / (n_bins * bin_size)
        return firing_rates, float(np.mean(firing_rates))

    def compute_firing_rate_across_time(
        self,
        time_points=None,
        spike_matrix=None,
        mask=None,
        window_size=None,
        step_size=None,
    ):
        """Compute sliding-window firing rates across time."""
        if time_points is None:
            time_points = self.spikeMatTimes
        if spike_matrix is None:
            spike_matrix = self.spikeMatLabels

        if mask is not None:
            spike_matrix = spike_matrix[:, mask]
            time_points = time_points[mask]

        time_points = np.asarray(time_points).reshape(-1)
        spike_matrix = np.asarray(spike_matrix, dtype=bool)
        dt = float(np.mean(np.diff(time_points)))

        if window_size is None:
            window_size = 10 * dt
        if step_size is None:
            step_size = dt

        window_samples = max(1, int(window_size / dt))
        step_samples = max(1, int(step_size / dt))
        n_windows = (len(time_points) - window_samples) // step_samples + 1
        n_neurons = spike_matrix.shape[1]

        firing_rates = np.zeros((n_windows, n_neurons))
        time_centers = np.zeros(n_windows)

        for i in range(n_windows):
            start_idx = i * step_samples
            end_idx = start_idx + window_samples
            window_spikes = np.sum(spike_matrix[start_idx:end_idx], axis=0)
            firing_rates[i] = window_spikes / window_size
            time_centers[i] = time_points[start_idx + window_samples // 2]

        return time_centers, firing_rates, np.mean(firing_rates, axis=1)

    def _apply_linearization_transform(
        self, results: Dict, l_function, isSleep: bool = False
    ) -> Dict:
        """Apply 1D linearization function to decoded and ground truth positions."""
        try:
            proj_pred, linear_pred = l_function(results["featurePred"])
            results.update({"projPred": proj_pred, "linearPred": linear_pred})
            if not isSleep:
                proj_true, linearTrue = l_function(results["featureTrue"])
                results.update({"projTruePos": proj_true, "linearTrue": linearTrue})
        except Exception as e:
            self.logger.error(f"Linearization failed: {e}")
            results["linearization_error"] = str(e)
        return results

    def _log_decoding_summary(self, outputResults: Dict):
        """Log summary statistics of decoding performance."""
        params = outputResults["decoding_params"]
        self.logger.info("=== Pynapple Decoding Summary ===")
        self.logger.info(f"Window size: {params['windowSizeMS']}ms")
        self.logger.info(f"Time steps: {params['n_time_steps']}")
        if "performance" in outputResults:
            perf = outputResults["performance"]
            self.logger.info(f"Mean error: {perf['mean_error']:.4f} units")
            self.logger.info(f"Median error: {perf['median_error']:.4f} units")
            self.logger.info(f"RMSE: {perf['rmse']:.4f} units")
            self.logger.info(f"Mean confidence: {perf['mean_confidence']:.3f}")
        if "cross_validation" in outputResults:
            cv = outputResults["cross_validation"]
            if "mean_cv_error" in cv:
                self.logger.info(
                    f"CV error: {cv['mean_cv_error']:.4f} +/- {cv['std_cv_error']:.4f}"
                )
        self.logger.info("=================================")

    def saveResults(
        self,
        test_output: Dict,
        folderName: float = 36,
        sleep: bool = False,
        sleepName: str = "Sleep",
        phase=None,
        cross_validate: bool = False,
        save_as_pickle: bool = True,
        folderResult: Optional[str] = None,
    ) -> None:
        """Save CSVs and pickle dictionary in the exact neuroencoders directory layout."""
        if folderResult is None:
            folderResult = self.folderResultSleep if sleep else self.folderResult

        if sleep:
            folderToSave = os.path.join(folderResult, str(folderName), sleepName)
            phase = ""
        else:
            folderToSave = os.path.join(folderResult, str(folderName))

        os.makedirs(folderToSave, exist_ok=True)
        self.logger.info(f"Saving results in {folderToSave}.")

        if phase is not None:
            suffix = f"_{phase}" if phase != "" else ""
        else:
            suffix = f"_{self.suffix}"
        if cross_validate:
            suffix += "_cv"

        pd.DataFrame(test_output["featurePred"]).to_csv(
            os.path.join(folderToSave, f"bayes_featurePred{suffix}.csv")
        )
        pd.DataFrame(test_output["proba"]).to_csv(
            os.path.join(folderToSave, f"bayes_proba{suffix}.csv")
        )

        if not sleep:
            pd.DataFrame(test_output["featureTrue"]).to_csv(
                os.path.join(folderToSave, f"bayes_featureTrue{suffix}.csv")
            )
            pd.DataFrame(test_output["posLoss"]).to_csv(
                os.path.join(folderToSave, f"bayes_posLoss{suffix}.csv")
            )

        pd.DataFrame(test_output["times"]).to_csv(
            os.path.join(folderToSave, f"bayes_timeStepsPred{suffix}.csv")
        )
        if not sleep:
            pd.DataFrame(test_output["speed_mask"]).to_csv(
                os.path.join(folderToSave, f"bayes_speedMask{suffix}.csv")
            )

        optional_keys = {
            "indexInDat": "bayes_indexInDat",
            "projPred": "bayes_projPredFeature",
            "linearPred": "bayes_linearPred",
        }
        if not sleep:
            optional_keys.update(
                {
                    "projTruePos": "bayes_projTrueFeature",
                    "linearTrue": "bayes_linearTrue",
                }
            )
        for key, prefix in optional_keys.items():
            if key in test_output:
                pd.DataFrame(test_output[key]).to_csv(
                    os.path.join(folderToSave, f"{prefix}{suffix}.csv")
                )

        if save_as_pickle:
            filename = os.path.join(folderToSave, f"bayes_decoding_results{suffix}.pkl")
            with open(filename, "wb") as f:
                pickle.dump(test_output, f, pickle.HIGHEST_PROTOCOL)

    def _update_last_bayes_symlink(self):
        """Update last_bayes symlink to point to the current experiment."""
        if not getattr(self.config, "update_symlink", False):
            return
        experiment_parent = os.path.abspath(
            os.path.join(self.projectPath.experimentPath, "..")
        )
        last_bayes_folder = os.path.abspath(
            os.path.join(experiment_parent, "last_bayes")
        )
        current_experiment_path = os.path.abspath(self.projectPath.experimentPath)

        if os.path.exists(last_bayes_folder):
            if os.path.islink(last_bayes_folder):
                current_target = os.path.abspath(os.readlink(last_bayes_folder))
                if current_target == current_experiment_path:
                    return
                try:
                    os.unlink(last_bayes_folder)
                except OSError as e:
                    self.logger.warning(f"Failed to remove existing symlink: {e}")
                    return
            else:
                self.logger.warning(f"{last_bayes_folder} exists but is not a symlink")
                return

        try:
            os.symlink(current_experiment_path, last_bayes_folder)
            print(f"Updated symlink: {last_bayes_folder} -> {current_experiment_path}")
        except OSError as e:
            self.logger.warning(f"Failed to create symlink: {e}")

    @staticmethod
    def _cluster_data_from_data_helper(data_helper) -> Optional[Dict]:
        """Build a minimal `clusterData` dict from `data_helper.get_spike_data()`."""
        if data_helper is None or not hasattr(data_helper, "get_spike_data"):
            return None
        try:
            raw_sg = data_helper.get_spike_data()
        except Exception:
            return None
        if raw_sg is None:
            return None

        sg = nap.TsGroup(raw_sg) if isinstance(raw_sg, dict) else raw_sg
        keys = list(sg.keys())
        if not keys:
            return None

        shank_info = getattr(data_helper, "shank_info", None)
        n_tetrodes = (
            int(np.max(np.asarray(shank_info))) + 1
            if shank_info is not None and np.asarray(shank_info).size > 0
            else 1
        )

        # Group units by tetrode if `shank_info` matches `len(keys)`, else put all in 1 group
        tetrode_units: Dict[int, List[Tuple[int, np.ndarray]]] = {
            t_i: [] for t_i in range(n_tetrodes)
        }
        has_shank_map = shank_info is not None and len(
            np.asarray(shank_info).reshape(-1)
        ) == len(keys)
        for u_pos, k in enumerate(keys):
            st = np.sort(np.asarray(sg[k].times(), dtype=np.float64)).reshape(-1, 1)
            t_idx = (
                int(np.asarray(shank_info).reshape(-1)[u_pos]) if has_shank_map else 0
            )
            t_idx = max(0, min(n_tetrodes - 1, t_idx))
            tetrode_units[t_idx].append((u_pos, st))

        spike_times_list = []
        spike_labels_list = []
        for t_idx in range(n_tetrodes):
            units = tetrode_units[t_idx]
            if not units:
                spike_times_list.append(np.empty((0, 1), dtype=np.float64))
                spike_labels_list.append(np.empty((0, 0), dtype=np.float64))
                continue
            n_clu = len(units)
            all_t = np.concatenate([u_st for _, u_st in units], axis=0)
            all_lbl = np.zeros((len(all_t), n_clu), dtype=np.float64)
            offset = 0
            for c_i, (_, u_st) in enumerate(units):
                n_s = len(u_st)
                all_lbl[offset : offset + n_s, c_i] = 1.0
                offset += n_s
            order = np.argsort(all_t[:, 0])
            spike_times_list.append(all_t[order])
            spike_labels_list.append(all_lbl[order])

        return {
            "Spike_times": spike_times_list,
            "Spike_labels": spike_labels_list,
        }


# ------------------------------------------------------------------
# Retro-compatible Module-Level Utility Functions
# ------------------------------------------------------------------


def find_next_bin(times, clusters, start, stop, start_time, stop_time):
    """Retro-compatible sliding index bin finder."""
    newStartID = stop
    while times[newStartID] < start_time:
        newStartID += 1
    newStopId = newStartID + 1
    while times[newStopId] < stop_time and newStopId <= len(times) - 1:
        newStopId += 1
    newStopId = newStopId - 1
    return newStartID, newStopId, clusters[newStartID : newStopId + 1]


def extract_spike_counts(firstSpikeNNTime, spikeMatTimes, window_size_s):
    """Extract spike counts and timestamps in [t, t + window_size_s)."""
    starts = np.asarray(firstSpikeNNTime, dtype=np.float64).reshape(-1)
    spikes = np.sort(np.asarray(spikeMatTimes, dtype=np.float64).reshape(-1))
    stops = starts + window_size_s

    left_idx = np.searchsorted(spikes, starts, side="left")
    right_idx = np.searchsorted(spikes, stops, side="left")
    spike_counts = right_idx - left_idx
    spike_times = [spikes[l:r] for l, r in zip(left_idx, right_idx)]
    return spike_counts, spike_times


def extract_spike_counts_keops(firstSpikeNNTime, spikeMatTimes, window_size_s):
    """
    Fast vectorized drop-in replacement for `extract_spike_counts_keops`.
    Matches the strict open-interval `(start, start + window_size_s)` semantics
    and `(N,)` return shape without PyKeOps compilation overhead.
    """
    starts = np.asarray(firstSpikeNNTime, dtype=np.float64).reshape(-1)
    spikes = np.sort(np.asarray(spikeMatTimes, dtype=np.float64).reshape(-1))
    stops = starts + window_size_s

    left_idx = np.searchsorted(spikes, starts, side="right")
    right_idx = np.searchsorted(spikes, stops, side="left")
    return np.maximum(0, right_idx - left_idx).astype(np.float64)


def extract_spike_counts_from_matrix(
    time_array, spike_matrix, spike_times, window_size
):
    """Extract spike counts per bin from a [T, M] spike matrix."""
    starts = np.asarray(time_array, dtype=np.float64).reshape(-1)
    st = np.asarray(spike_times, dtype=np.float64).reshape(-1)
    mat = np.asarray(spike_matrix)

    n_bins = len(starts)
    _, m_units = mat.shape
    spike_counts = np.zeros((n_bins, m_units), dtype=int)
    spike_times_per_bin = [[None] * m_units for _ in range(n_bins)]

    left_idx = np.searchsorted(st, starts, side="left")
    right_idx = np.searchsorted(st, starts + window_size, side="left")

    for i, (l, r) in enumerate(zip(left_idx, right_idx)):
        if r <= l:
            continue
        sub_mat = mat[l:r]
        sub_t = st[l:r]
        spike_counts[i, :] = sub_mat.sum(axis=0)
        for m in range(m_units):
            spike_times_per_bin[i][m] = sub_t[sub_mat[:, m] > 0]

    return spike_counts, spike_times_per_bin


def extract_spike_counts_matrix_keops(
    time_array, spike_matrix, spike_times, window_size
):
    """
    Fast vectorized drop-in replacement for `extract_spike_counts_matrix_keops`.
    Returns `(N, M)` float64 spike counts in `(start, start + window_size)`.
    """
    starts = np.asarray(time_array, dtype=np.float64).reshape(-1)
    st = np.asarray(spike_times, dtype=np.float64).reshape(-1)
    mat = np.asarray(spike_matrix, dtype=np.float64)

    order = np.argsort(st)
    st_sorted = st[order]
    mat_sorted = mat[order]

    cum_mat = np.vstack(
        [np.zeros((1, mat.shape[1]), dtype=np.float64), np.cumsum(mat_sorted, axis=0)]
    )
    left_idx = np.searchsorted(st_sorted, starts, side="right")
    right_idx = np.searchsorted(st_sorted, starts + window_size, side="left")
    right_idx = np.maximum(left_idx, right_idx)

    return cum_mat[right_idx] - cum_mat[left_idx]


def parallel_pred_as_NN(
    firstSpikeNNtime,
    windowSize,
    allPoisson,
    clusters,
    clustersTime,
    logRF,
    occupancy,
    return_full_posteriors=False,
    spatial_shape=None,
    mode="argmax",
):
    """
    Retro-compatible standalone Pynapple decoding helper matching the legacy
    `parallel_pred_as_NN` function signature and `(N, 1)` output shapes.
    """
    if isinstance(windowSize, int) or windowSize > 0.9:
        raise ValueError(
            "windowSize must be a float in seconds, typically around 0.036 for neural decoding."
        )

    t_pred = np.asarray(firstSpikeNNtime, dtype=np.float64).reshape(-1)
    grid_h, grid_w = logRF[0][0].shape
    x_centers = np.linspace(0.5 / grid_w, 1.0 - 0.5 / grid_w, grid_w)
    y_centers = np.linspace(0.5 / grid_h, 1.0 - 0.5 / grid_h, grid_h)
    x_grid_2d, y_grid_2d = np.meshgrid(x_centers, y_centers, indexing="xy")

    tc_list = []
    ts_dict = {}
    unit_idx = 0
    for tet_idx in range(len(clusters)):
        st = np.asarray(clustersTime[tet_idx], dtype=np.float64).reshape(-1)
        lbl = np.asarray(clusters[tet_idx])
        for clu_idx in range(lbl.shape[1]):
            rate_hw = np.exp(logRF[tet_idx][clu_idx])
            tc_list.append(rate_hw.T)  # (GRID_W, GRID_H)
            ts_dict[unit_idx] = nap.Ts(t=np.sort(st[lbl[:, clu_idx] > 0.5]))
            unit_idx += 1

    tc_xr = xr.DataArray(
        np.stack(tc_list, axis=0),
        dims=["unit", "x", "y"],
        coords={"unit": np.arange(unit_idx), "x": x_centers, "y": y_centers},
    )
    spike_group = nap.TsGroup(ts_dict)
    decode_iset = nap.IntervalSet(
        start=[float(t_pred[0])], end=[float(t_pred[-1]) + windowSize]
    )

    decoded_tsd, proba_tsd = nap.decode_bayes(
        tuning_curves=tc_xr,
        data=spike_group,
        epochs=decode_iset,
        bin_size=windowSize,
        sliding_window_size=3,
        uniform_prior=True,
    )

    raw_probs = np.swapaxes(np.asarray(proba_tsd, dtype=np.float64), 1, 2)
    raw_probs = np.nan_to_num(raw_probs, nan=0.0, posinf=0.0, neginf=0.0)
    sums = np.sum(raw_probs, axis=(1, 2), keepdims=True)
    raw_probs = np.where(
        sums > 0, raw_probs / np.maximum(sums, 1e-12), 1.0 / (grid_h * grid_w)
    )

    bin_t = np.asarray(decoded_tsd.t, dtype=np.float64)
    target_centers = t_pred + 0.5 * windowSize
    nearest_idx = np.clip(np.searchsorted(bin_t, target_centers), 0, len(bin_t) - 1)
    aligned_probs = raw_probs[nearest_idx]

    max_probs = np.max(aligned_probs, axis=(1, 2)).reshape(-1, 1)
    if mode == "expectation":
        px = np.sum(aligned_probs * x_grid_2d[None, :, :], axis=(1, 2))
        py = np.sum(aligned_probs * y_grid_2d[None, :, :], axis=(1, 2))
        ix = np.clip(np.searchsorted(x_centers, px), 0, grid_w - 1)
        iy = np.clip(np.searchsorted(y_centers, py), 0, grid_h - 1)
        max_indices = np.ravel_multi_index((iy, ix), (grid_h, grid_w)).reshape(-1, 1)
    else:
        max_indices = np.argmax(
            aligned_probs.reshape(len(aligned_probs), -1), axis=1
        ).reshape(-1, 1)

    if return_full_posteriors:
        out_shape = spatial_shape if spatial_shape is not None else (grid_h, grid_w)
        return (
            max_probs,
            max_indices,
            aligned_probs.reshape(len(aligned_probs), *out_shape),
        )
    return (max_probs, max_indices)


# ------------------------------------------------------------------
# Legacy Trainer (preserved verbatim for retro-compatibility)
# ------------------------------------------------------------------


class LegacyTrainer:
    def __init__(
        self, projectPath, bandwidth=None, kernel="gaussian", masking_factor=20
    ):
        self.projectPath = projectPath
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.masking_factor = masking_factor
        self.clusterData = import_clusters.load_spike_sorting(self.projectPath)

    def train_order_by_pos(self, behaviorData, l_function=None, **kwargs):
        onTheFlyCorrection = kwargs.get("onTheFlyCorrection", False)

        nbSpikes = [a.shape[0] for a in self.clusterData["Spike_labels"]]
        nbNeurons = [a.shape[1] for a in self.clusterData["Spike_labels"]]
        spikeMatLabels = np.zeros([np.sum(nbSpikes), np.sum(nbNeurons)])
        spikeMatTimes = np.zeros([np.sum(nbSpikes), 1])
        cnbSpikes = np.cumsum(nbSpikes)
        cnbNeurons = np.cumsum(nbNeurons)
        for id in range(len(nbSpikes)):
            if id > 0:
                spikeMatLabels[
                    cnbSpikes[id - 1] : cnbSpikes[id],
                    cnbNeurons[id - 1] : cnbNeurons[id],
                ] = self.clusterData["Spike_labels"][id]
                spikeMatTimes[cnbSpikes[id - 1] : cnbSpikes[id], :] = self.clusterData[
                    "Spike_times"
                ][id]
            else:
                spikeMatLabels[0 : cnbSpikes[id], 0 : cnbNeurons[id]] = (
                    self.clusterData["Spike_labels"][id]
                )
                spikeMatTimes[0 : cnbSpikes[id], :] = self.clusterData["Spike_times"][
                    id
                ]

        spikeorder = np.argsort(spikeMatTimes[:, 0])
        self.spikeMatLabels = spikeMatLabels[spikeorder, :]
        self.spikeMatTimes = spikeMatTimes[spikeorder, :]
        if onTheFlyCorrection:
            bayesMatrices = self.train(behaviorData, onTheFlyCorrection=True)
        else:
            bayesMatrices = self.train(behaviorData, onTheFlyCorrection=False)
        preferredPos = []
        for _, rateGroup in enumerate(bayesMatrices["rateFunctions"]):
            for id in range(len(rateGroup) // 2 + 1):
                for idy in range(4):
                    if 4 * id + idy < len(rateGroup):
                        trRateGroup = np.transpose(rateGroup[4 * id + idy][:, :])
                        posX = np.unravel_index(
                            np.argmax(trRateGroup), shape=trRateGroup.shape
                        )
                        preferredPos = preferredPos + [
                            [
                                bayesMatrices["bins"][0][posX[1]],
                                bayesMatrices["bins"][1][posX[0]],
                            ]
                        ]
        preferredPos = np.array(preferredPos)
        _, linearPreferredPos = l_function(preferredPos)
        self.linearPosArgSort = np.argsort(linearPreferredPos)
        self.linearPreferredPos = linearPreferredPos[self.linearPosArgSort]
        self.spikeMatLabels = self.spikeMatLabels[:, self.linearPosArgSort]
        bs = [np.stack(b) for b in bayesMatrices["rateFunctions"]]
        placefields = np.concatenate(bs)
        self.orderedPlaceFields = placefields[self.linearPosArgSort, :]

        return bayesMatrices

    def train(self, behaviorData, onTheFlyCorrection=False):
        Marginal_rate_functions = []
        Rate_functions = []
        Spike_positions = []
        Mutual_info = []
        n_tetrodes = len(self.clusterData["Spike_labels"])
        maxPos = np.max(
            behaviorData["Positions"][
                np.logical_not(np.isnan(np.sum(behaviorData["Positions"], axis=1)))
            ]
        )
        pos_times = behaviorData["positionTime"][:, 0]
        tetrode_speed_filter_spiketimes = []
        print("Aligning speed-filter with spike times")
        for tetrode in tqdm(range(n_tetrodes)):
            st = self.clusterData["Spike_times"][tetrode][:, 0]
            matching_pos_time = np.argmin(
                np.abs(pos_times[None, :] - st[:, None]), axis=1
            )
            speed_mask = behaviorData["Times"]["speedFilter"][matching_pos_time]
            tetrode_speed_filter_spiketimes += [speed_mask]

        if self.bandwidth is None:
            self.bandwidth = behaviorData["Bandwidth"]
        selected_positions = behaviorData["Positions"][
            reduce(
                np.intersect1d,
                (
                    np.where(behaviorData["Times"]["speedFilter"]),
                    inEpochs(
                        behaviorData["positionTime"][:, 0],
                        behaviorData["Times"]["trainEpochs"],
                    ),
                ),
            )
        ]
        if onTheFlyCorrection:
            selected_positions = selected_positions / maxPos
        selected_positions = selected_positions[
            np.logical_not(np.isnan(np.sum(selected_positions, axis=1))), :
        ]

        gridFeature, Occupation = butils.kdenD(
            selected_positions, self.bandwidth, kernel=self.kernel
        )
        Occupation[Occupation == 0] = np.min(Occupation[Occupation != 0])
        mask = Occupation > (np.max(Occupation) / self.masking_factor)
        Occupation_inverse = 1 / Occupation
        Occupation_inverse[Occupation_inverse == np.inf] = 0
        Occupation_inverse = np.multiply(Occupation_inverse, mask)

        print("Building marginal rate and local rate functions")
        for tetrode in tqdm(range(n_tetrodes)):
            tetrodewisePos = self.clusterData["Spike_positions"][tetrode][
                reduce(
                    np.intersect1d,
                    (
                        np.where(tetrode_speed_filter_spiketimes[tetrode]),
                        inEpochs(
                            self.clusterData["Spike_times"][tetrode][:, 0],
                            behaviorData["Times"]["trainEpochs"],
                        ),
                    ),
                )
            ]
            if onTheFlyCorrection:
                tetrodewisePos = tetrodewisePos / maxPos
            tetrodewisePos = tetrodewisePos[
                np.logical_not(np.isnan(np.sum(tetrodewisePos, axis=1))), :
            ]
            gridFeature, MRF = butils.kdenD(
                tetrodewisePos, self.bandwidth, edges=gridFeature, kernel=self.kernel
            )
            MRF[MRF == 0] = np.min(MRF[MRF != 0])
            MRF = MRF / np.sum(MRF)
            MRF = (
                np.shape(tetrodewisePos)[0]
                * np.multiply(MRF, Occupation_inverse)
                / behaviorData["Times"]["learning"]
            )
            Marginal_rate_functions.append(MRF)
            Local_rate_functions = []
            Local_Spike_positions = []
            LocalMutualInfo = []

            for label in range(np.shape(self.clusterData["Spike_labels"][tetrode])[1]):
                clusterwisePos = self.clusterData["Spike_positions"][tetrode][
                    reduce(
                        np.intersect1d,
                        (
                            np.where(tetrode_speed_filter_spiketimes[tetrode]),
                            np.where(
                                self.clusterData["Spike_labels"][tetrode][:, label] == 1
                            ),
                            inEpochs(
                                self.clusterData["Spike_times"][tetrode][:, 0],
                                behaviorData["Times"]["trainEpochs"],
                            ),
                        ),
                    )
                ]
                if onTheFlyCorrection:
                    clusterwisePos = clusterwisePos / maxPos
                clusterwisePos = clusterwisePos[
                    np.logical_not(np.isnan(np.sum(clusterwisePos, axis=1))), :
                ]
                if np.shape(clusterwisePos)[0] != 0:
                    gridFeature, LRF = butils.kdenD(
                        clusterwisePos,
                        self.bandwidth,
                        edges=gridFeature,
                        kernel=self.kernel,
                    )
                    LRF[LRF == 0] = np.min(LRF[LRF != 0])
                    LRF = LRF / np.sum(LRF)
                    LRF = (
                        np.shape(clusterwisePos)[0]
                        * np.multiply(LRF, Occupation_inverse)
                        / behaviorData["Times"]["learning"]
                    )
                    Local_rate_functions.append(LRF)
                else:
                    Local_rate_functions.append(np.ones(np.shape(Occupation)))
                Local_Spike_positions.append(clusterwisePos)
                LRF = Local_rate_functions[-1]
                mutualInfo = np.sum(
                    Occupation[LRF > 0]
                    * LRF[LRF > 0]
                    / (np.mean(LRF))
                    * np.log(LRF[LRF > 0] / (np.mean(LRF)))
                    / np.log(2)
                )
                LocalMutualInfo.append(mutualInfo)

            Rate_functions.append(Local_rate_functions)
            Spike_positions.append(Local_Spike_positions)
            Mutual_info.append(LocalMutualInfo)

        return {
            "Occupation": Occupation,
            "Marginal rate functions": Marginal_rate_functions,
            "Rate functions": Rate_functions,
            "Bins": [np.unique(gridFeature[i]) for i in range(len(gridFeature))],
            "Spike_positions": Spike_positions,
            "Mutual_info": Mutual_info,
        }

    def test(self, bayesMatrices, behaviorData, windowSize=36):
        windowSize = windowSize / 1000

        print("\nBUILDING POSITION PROBAS")
        guessed_clusters_time = [
            self.clusterData["Spike_times"][tetrode][
                inEpochs(
                    self.clusterData["Spike_times"][tetrode][:, 0],
                    behaviorData["Times"]["testEpochs"],
                )
            ]
            for tetrode in range(len(self.clusterData["Spike_times"]))
        ]
        guessed_clusters = [
            self.clusterData["Spike_labels"][tetrode][
                inEpochs(
                    self.clusterData["Spike_times"][tetrode][:, 0],
                    behaviorData["Times"]["testEpochs"],
                )
            ]
            for tetrode in range(len(self.clusterData["Spike_times"]))
        ]

        Occupation, Marginal_rate_functions, Rate_functions = [
            bayesMatrices[key]
            for key in ["Occupation", "Marginal rate functions", "Rate functions"]
        ]
        mask = Occupation > (np.max(Occupation) / self.masking_factor)

        testEpochs = behaviorData["Times"]["testEpochs"]
        Ttest = np.sum(
            [
                testEpochs[2 * i + 1] - testEpochs[2 * i]
                for i in range(len(testEpochs) // 2)
            ]
        )
        n_bins = math.floor(Ttest / windowSize)
        timeEachTestEpoch = [
            testEpochs[2 * i + 1] - testEpochs[2 * i]
            for i in range(len(testEpochs) // 2)
        ]
        cumTimeEachTestEpoch = np.cumsum(timeEachTestEpoch)
        cumTimeEachTestEpoch = np.concatenate([[0], cumTimeEachTestEpoch])

        def binToEpoch(x):
            return np.where(
                ((x * windowSize - cumTimeEachTestEpoch[0:-1]) >= 0)
                * ((x * windowSize - cumTimeEachTestEpoch[1:]) < 0)
            )[0][0]

        binToEpochArray = [binToEpoch(bins) for bins in range(n_bins)]
        firstBinEpoch = [
            np.min(np.where(np.equal(binToEpochArray, epochId))[0])
            for epochId in range(len(timeEachTestEpoch))
        ]
        All_Poisson_term = [
            np.exp((-windowSize) * Marginal_rate_functions[tetrode])
            for tetrode in range(len(guessed_clusters))
        ]
        All_Poisson_term = reduce(np.multiply, All_Poisson_term)

        log_RF = []
        for tetrode in range(np.shape(Rate_functions)[0]):
            temp = []
            for cluster in range(np.shape(Rate_functions[tetrode])[0]):
                temp.append(
                    np.log(
                        Rate_functions[tetrode][cluster]
                        + np.min(
                            Rate_functions[tetrode][cluster][
                                Rate_functions[tetrode][cluster] != 0
                            ]
                        )
                    )
                )
            log_RF.append(temp)

        position_proba = [np.ones(np.shape(Occupation))] * n_bins
        position_true = [np.ones(2)] * n_bins
        nSpikes = []
        times = []
        for bin in range(n_bins):
            bin_start_time = (
                testEpochs[2 * binToEpoch(bin)]
                + (bin - firstBinEpoch[binToEpoch(bin)]) * windowSize
            )
            bin_stop_time = bin_start_time + windowSize
            times.append(bin_start_time)

            binSpikes = 0
            tetrodes_contributions = [All_Poisson_term]

            for tetrode in range(len(guessed_clusters)):
                bin_probas = guessed_clusters[tetrode][
                    np.intersect1d(
                        np.where(guessed_clusters_time[tetrode][:, 0] > bin_start_time),
                        np.where(guessed_clusters_time[tetrode][:, 0] < bin_stop_time),
                    )
                ]
                bin_clusters = np.sum(bin_probas, 0)
                binSpikes = binSpikes + np.sum(bin_clusters)

                if np.sum(bin_clusters) > 0.5:
                    spike_pattern = reduce(
                        np.multiply,
                        [
                            np.exp(log_RF[tetrode][cluster] * bin_clusters[cluster])
                            for cluster in range(np.shape(bin_clusters)[0])
                        ],
                    )
                else:
                    spike_pattern = np.multiply(np.ones(np.shape(Occupation)), mask)

                tetrodes_contributions.append(spike_pattern)

            nSpikes.append(binSpikes)
            position_proba[bin] = reduce(np.multiply, tetrodes_contributions)
            position_proba[bin] = position_proba[bin] / np.sum(position_proba[bin])
            position_true_mean = np.nanmean(
                behaviorData["Positions"][
                    reduce(
                        np.intersect1d,
                        (
                            np.where(
                                behaviorData["positionTime"][:, 0] > bin_start_time
                            ),
                            np.where(
                                behaviorData["positionTime"][:, 0] < bin_stop_time
                            ),
                        ),
                    )
                ],
                axis=0,
            )
            position_true[bin] = (
                position_true[bin - 1]
                if np.isnan(position_true_mean).any()
                else position_true_mean
            )

        position_true[0] = position_true[1]
        print("\nDecoding finished")

        allProba = [
            np.unravel_index(np.argmax(position_proba[bin]), position_proba[bin].shape)
            for bin in range(len(nSpikes))
        ]
        bestProba = [np.max(position_proba[bin]) for bin in range(len(nSpikes))]
        position_guessed = [
            [
                bayesMatrices["Bins"][i][allProba[bin][i]]
                for i in range(len(bayesMatrices["Bins"]))
            ]
            for bin in range(len(nSpikes))
        ]
        inferResults = np.concatenate(
            [np.array(position_guessed), np.array(bestProba).reshape([-1, 1])], axis=-1
        )

        return {
            "inferring": inferResults,
            "pos": np.array(position_true),
            "probaMaps": position_proba,
            "times": np.array(times),
            "nSpikes": np.array(nSpikes),
        }

    def full_proba_decoding(
        self, behaviorData, bayesMatrices, timeStepPred, windowSize=36, useTrain=True
    ):
        windowSize = windowSize / 1000
        epoch_key = "trainEpochs" if useTrain else "testEpochs"
        guessed_clusters_time = [
            self.clusterData["Spike_times"][tetrode][
                inEpochs(
                    self.clusterData["Spike_times"][tetrode][:, 0],
                    behaviorData["Times"][epoch_key],
                )
            ]
            for tetrode in range(len(self.clusterData["Spike_times"]))
        ]
        guessed_clusters = [
            self.clusterData["Spike_labels"][tetrode][
                inEpochs(
                    self.clusterData["Spike_times"][tetrode][:, 0],
                    behaviorData["Times"][epoch_key],
                )
            ]
            for tetrode in range(len(self.clusterData["Spike_times"]))
        ]
        Occupation, Marginal_rate_functions, Rate_functions = [
            bayesMatrices[key]
            for key in ["Occupation", "Marginal rate functions", "Rate functions"]
        ]
        mask = Occupation > (np.max(Occupation) / self.masking_factor)

        All_Poisson_term = [
            np.exp((-windowSize) * Marginal_rate_functions[tetrode])
            for tetrode in range(len(guessed_clusters))
        ]
        All_Poisson_term = reduce(np.multiply, All_Poisson_term)

        log_RF = []
        for tetrode in range(np.shape(Rate_functions)[0]):
            temp = []
            for cluster in range(np.shape(Rate_functions[tetrode])[0]):
                temp.append(
                    np.log(
                        Rate_functions[tetrode][cluster]
                        + np.min(
                            Rate_functions[tetrode][cluster][
                                Rate_functions[tetrode][cluster] != 0
                            ]
                        )
                    )
                )
            log_RF.append(temp)

        position_probas = []
        for bin in tqdm(timeStepPred):
            bin_start_time = bin
            bin_stop_time = bin_start_time + windowSize
            tetrodes_contributions = [All_Poisson_term]
            for tetrode in range(len(guessed_clusters)):
                bin_probas = guessed_clusters[tetrode][
                    np.intersect1d(
                        np.where(guessed_clusters_time[tetrode][:, 0] > bin_start_time),
                        np.where(guessed_clusters_time[tetrode][:, 0] < bin_stop_time),
                    )
                ]
                bin_clusters = np.sum(bin_probas, 0)
                if np.sum(bin_clusters) > 0.5:
                    spike_pattern = reduce(
                        np.multiply,
                        [
                            np.exp(log_RF[tetrode][cluster] * bin_clusters[cluster])
                            for cluster in range(np.shape(bin_clusters)[0])
                        ],
                    )
                else:
                    spike_pattern = np.multiply(np.ones(np.shape(Occupation)), mask)
                tetrodes_contributions.append(spike_pattern)
            position_proba = reduce(np.multiply, tetrodes_contributions)
            position_proba = np.multiply(position_proba, Occupation)
            position_proba = position_proba / np.sum(position_proba)
            position_probas.append(position_proba)
        return np.array(position_probas).reshape(-1)
