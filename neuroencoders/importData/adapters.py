"""
Dataset adapters for neuroencoders.
Normalizes raw ephys (SpikeInterface) and behavior/epochs (Pynapple)
across MOBS legacy, CRCNS hc-2/hc-3 (NeuroScope), and future formats (IBL).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pynapple as nap

try:
    import spikeinterface as si
    import spikeinterface.extractors as se

    HAS_SI = True
except ImportError:
    HAS_SI = False


@dataclass
class RecordingGeometry:
    """Inferred probe/shank geometry."""

    n_groups: int
    n_channels_per_group: List[int]
    channel_groups: List[List[int]]  # list of channel indices per shank/group
    sampling_frequency: float

    @property
    def max_channels_per_group(self) -> int:
        return max(self.n_channels_per_group) if self.n_channels_per_group else 0


class DatasetAdapter(ABC):
    """Base interface for all dataset formats."""

    def __init__(self, data_path: Union[str, Path]):
        self.data_path = Path(data_path)

    @abstractmethod
    def load_recording(self):
        """Return a SpikeInterface BaseRecording (or None for pure legacy fallback)."""

    @abstractmethod
    def load_behavior(self) -> nap.TsdFrame:
        """Return behavioral targets as a Pynapple TsdFrame (time in seconds)."""

    @abstractmethod
    def get_geometry(self) -> RecordingGeometry:
        """Return inferred nGroups, nChannelsPerGroup, and channel mapping."""

    @abstractmethod
    def get_session_intervals(self) -> Dict[str, nap.IntervalSet]:
        """Return named session intervals (useful for multi-.dat animals)."""

    def get_default_epochs(self) -> Dict[str, nap.IntervalSet]:
        """Return any pre-labeled epochs available on disk."""
        return {}


# ---------------------------------------------------------------------------
# 1. Legacy MOBS Adapter (100% retro-compatible)
# ---------------------------------------------------------------------------
class MobsLegacyAdapter(DatasetAdapter):
    """
    Wraps the classical MOBS directory layout (.xml, .dat, nnBehavior.mat).
    Keeps legacy XML parsing intact while optionally exposing SpikeInterface.
    """

    def __init__(self, data_path: Union[str, Path]):
        super().__init__(data_path)
        xmls = sorted(self.data_path.glob("*.xml"))
        if not xmls:
            raise FileNotFoundError(
                f"No .xml file found in MOBS folder: {self.data_path}"
            )
        self.xml_path = xmls[0]
        dats = sorted(self.data_path.glob("*.dat")) + sorted(
            self.data_path.glob("*/*.dat")
        )
        self.dat_path = dats[0] if dats else None

    @staticmethod
    def _parse_xml_groups(xml_path: Path) -> Tuple[List[List[int]], float, int]:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        sr = float(root.findtext(".//acquisitionSystem/samplingRate", default="20000"))
        n_channels = int(root.findtext(".//acquisitionSystem/nChannels", default="0"))

        groups: List[List[int]] = []
        for grp in root.findall(".//spikeDetection/channelGroups/group"):
            chans = [
                int(ch.text)
                for ch in grp.findall("./channels/channel")
                if ch.text is not None and ch.attrib.get("skip", "0") != "1"
            ]
            if chans:
                groups.append(chans)

        # Fallback only if <spikeDetection> channelGroups is absent
        if not groups:
            for grp in root.findall(".//anatomicalDescription/channelGroups/group"):
                chans = [
                    int(ch.text)
                    for ch in grp.findall("channel")
                    if ch.text is not None and ch.attrib.get("skip", "0") != "1"
                ]
                if chans:
                    groups.append(chans)

        return groups, sr, n_channels

    def load_behavior(self) -> nap.TsdFrame:
        """
        Loads nnBehavior.mat (supporting both legacy MAT and HDF5 v7.3)
        into a Pynapple TsdFrame.
        """
        beh_path = self.data_path / "nnBehavior.mat"
        if not beh_path.exists():
            return nap.TsdFrame(t=np.array([]), d=np.empty((0, 2)), columns=["x", "y"])

        try:
            import h5py

            is_v73 = h5py.is_hdf5(str(beh_path))
        except ImportError:
            is_v73 = False

        if is_v73:
            import h5py

            with h5py.File(str(beh_path), "r") as f:
                beh = f["behavior"]
                pos = np.asarray(beh["positions"][:], dtype=float)
                t = np.asarray(beh["position_time"][:], dtype=float)

            # MATLAB v7.3 arrays often come in transposed/singleton shapes
            t = np.squeeze(t)
            if t.ndim > 1:
                t = t[:, 0] if t.shape[0] > t.shape[1] else t[0, :]

            if (
                pos.ndim == 2
                and t.size > 0
                and pos.shape[1] == t.size
                and pos.shape[0] != t.size
            ):
                pos = pos.T
            elif pos.ndim == 1:
                pos = pos[:, None]

            cols = [f"dim_{i}" for i in range(pos.shape[1])]
            return nap.TsdFrame(t=t, d=pos, columns=cols)

        import scipy.io as sio

        mat = sio.loadmat(str(beh_path), squeeze_me=True, struct_as_record=False)
        beh = mat.get("behavior", mat)
        if hasattr(beh, "positions") and hasattr(beh, "position_time"):
            t = np.asarray(beh.position_time, dtype=float).ravel()
            pos = np.asarray(beh.positions, dtype=float)
            if pos.ndim == 1:
                pos = pos[:, None]
            cols = [f"dim_{i}" for i in range(pos.shape[1])]
            return nap.TsdFrame(t=t, d=pos, columns=cols)

        return nap.TsdFrame(t=np.array([]), d=np.empty((0, 2)), columns=["x", "y"])

    def get_geometry(self) -> RecordingGeometry:
        groups, sr, _ = self._parse_xml_groups(self.xml_path)
        return RecordingGeometry(
            n_groups=len(groups),
            n_channels_per_group=[len(g) for g in groups],
            channel_groups=groups,
            sampling_frequency=sr,
        )

    def get_session_intervals(self) -> Dict[str, nap.IntervalSet]:
        rec = self.load_recording()
        if rec is not None:
            dur = rec.get_total_duration()
            return {self.data_path.name: nap.IntervalSet(start=[0.0], end=[dur])}
        return {}

    def load_recording(self):
        """Load binary recording (.dat) via SpikeInterface using XML geometry."""
        if getattr(self, "_recording", None) is not None:
            return self._recording

        import spikeinterface.extractors as se

        dat_files = sorted(self.data_path.glob("*.dat"))
        print(dat_files)
        if not dat_files:
            dat_files = sorted(self.data_path.glob("*/*.dat"))

        if not dat_files:
            raise FileNotFoundError(f"No .dat file found in {self.data_path}")

        _, sr, n_channels = self._parse_xml_groups(self.xml_path)
        rec = se.read_binary(
            file_paths=[str(p) for p in dat_files],
            sampling_frequency=sr,
            num_channels=n_channels,
            dtype="int16",
        )
        self._recording = rec
        return self._recording


# ---------------------------------------------------------------------------
# 2. NeuroScope Adapter for CRCNS hc-2 / hc-3 (Single & Multi-.dat)
# ---------------------------------------------------------------------------
class NeuroscopeAdapter(DatasetAdapter):
    """
    Adapter for CRCNS hc-2 / hc-3 NeuroScope datasets (.dat, .xml, .whl).

    Supports two modes:
      - session_mode="single": `data_path` is a single session folder (or .dat file).
      - session_mode="multi":  `data_path` is an animal folder containing multiple
        session subfolders or multiple .dat files (e.g., ec013.527, ec013.528),
        concatenated lazily via SpikeInterface `concatenate_recordings`.
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        session_mode: str = "auto",
        sessions: Optional[Sequence[str]] = None,
        whl_sampling_rate: float = 39.0625,  # standard hc-2 LED tracking rate
    ):
        super().__init__(data_path)
        self.whl_sampling_rate = whl_sampling_rate
        self.session_entries: List[Tuple[str, Path, Path, Optional[Path]]] = []
        self._discover_sessions(session_mode, sessions)
        self._recording = None
        self._session_intervals: Dict[str, nap.IntervalSet] = {}

    def _discover_sessions(self, session_mode: str, sessions: Optional[Sequence[str]]):
        """Find (session_name, dat_path, xml_path, whl_path) tuples."""
        p = self.data_path
        if p.is_file() and p.suffix == ".dat":
            xml = p.with_suffix(".xml")
            whl = p.with_suffix(".whl")
            self.session_entries = [(p.stem, p, xml, whl if whl.exists() else None)]
            return

        # Check for .dat files directly inside data_path
        direct_dats = sorted(p.glob("*.dat"))
        # Check for subdirectories containing .dat files (typical hc-2 animal layout)
        sub_dats = sorted(p.glob("*/*.dat"))

        candidates = []
        if session_mode == "single" or (
            session_mode == "auto" and len(direct_dats) == 1 and not sub_dats
        ):
            dats = direct_dats[:1] if direct_dats else sub_dats[:1]
        else:
            dats = direct_dats if direct_dats else sub_dats

        for dat in dats:
            name = dat.stem
            if sessions is not None and name not in sessions:
                continue
            xml = dat.with_suffix(".xml")
            if not xml.exists():
                # Fallback to any xml in the same folder
                xmls = list(dat.parent.glob("*.xml"))
                xml = xmls[0] if xmls else xml
            whl = dat.with_suffix(".whl")
            candidates.append((name, dat, xml, whl if whl.exists() else None))

        if not candidates:
            raise FileNotFoundError(
                f"No NeuroScope .dat sessions found in {self.data_path}"
            )
        self.session_entries = candidates

    @staticmethod
    def _parse_xml_groups(xml_path: Path) -> Tuple[List[List[int]], float, int]:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        sr = float(root.findtext(".//acquisitionSystem/samplingRate", default="20000"))
        n_channels = int(root.findtext(".//acquisitionSystem/nChannels", default="0"))

        groups: List[List[int]] = []
        for grp in root.findall(".//spikeDetection/channelGroups/group"):
            chans = [
                int(ch.text)
                for ch in grp.findall("./channels/channel")
                if ch.text is not None and ch.attrib.get("skip", "0") != "1"
            ]
            if chans:
                groups.append(chans)

        # Fallback only if <spikeDetection> channelGroups is absent
        if not groups:
            for grp in root.findall(".//anatomicalDescription/channelGroups/group"):
                chans = [
                    int(ch.text)
                    for ch in grp.findall("channel")
                    if ch.text is not None and ch.attrib.get("skip", "0") != "1"
                ]
                if chans:
                    groups.append(chans)

        return groups, sr, n_channels

    def load_recording(self):
        if self._recording is not None:
            return self._recording
        if not HAS_SI:
            raise ImportError("spikeinterface is required for NeuroscopeAdapter.")

        recs = []
        self._session_intervals = {}
        t_offset = 0.0

        for name, dat_path, xml_path, _ in self.session_entries:
            groups, sr, n_channels = self._parse_xml_groups(xml_path)
            try:
                rec = se.read_neuroscope_recording(str(dat_path.parent))
            except Exception:
                rec = se.read_binary(
                    file_paths=str(dat_path),
                    sampling_frequency=sr,
                    dtype="int16",
                    num_channels=n_channels,
                )

            # Ensure channel group property is set cleanly
            ch_group = np.full(rec.get_num_channels(), -1, dtype=int)
            for g_idx, chans in enumerate(groups):
                for c in chans:
                    if c < rec.get_num_channels():
                        ch_group[c] = g_idx
            rec.set_property("group", ch_group)

            dur = rec.get_total_duration()
            self._session_intervals[name] = nap.IntervalSet(
                start=[t_offset], end=[t_offset + dur]
            )
            t_offset += dur
            recs.append(rec)

        if len(recs) == 1:
            self._recording = recs[0]
        else:
            # Lazy mono-segment concatenation across sessions for full-animal training
            self._recording = si.concatenate_recordings(recs)
        return self._recording

    def load_behavior(self) -> nap.TsdFrame:
        """
        Loads .whl files across all selected sessions, replacing -1 with NaN
        and aligning timestamps to the concatenated recording timeline.
        """
        if not self._session_intervals:
            self.load_recording()

        all_t = []
        all_pos = []

        for name, _, _, whl_path in self.session_entries:
            if whl_path is None or not whl_path.exists():
                continue
            t_start = float(self._session_intervals[name].start[0])
            raw = np.loadtxt(str(whl_path), dtype=float)
            if raw.ndim == 1:
                raw = raw[:, None]
            # hc-2 .whl uses -1 for occluded LEDs
            raw[raw < 0] = np.nan
            # If 4 columns (2 LEDs: x1, y1, x2, y2), compute midpoint (x, y)

            if raw.shape[1] == 4:
                x1, y1, x2, y2 = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
                both_nan_x = np.isnan(x1) & np.isnan(x2)
                both_nan_y = np.isnan(y1) & np.isnan(y2)
                x = np.where(
                    both_nan_x, np.nan, np.nanmean(np.column_stack([x1, x2]), axis=1)
                )
                y = np.where(
                    both_nan_y, np.nan, np.nanmean(np.column_stack([y1, y2]), axis=1)
                )
                hd = np.arctan2(y2 - y1, x2 - x1)
                pos = np.column_stack([x, y, hd])
            else:
                pos = raw[:, :2] if raw.shape[1] >= 2 else raw

            t = t_start + np.arange(len(pos)) / self.whl_sampling_rate
            all_t.append(t)
            all_pos.append(pos)

        if not all_t:
            return nap.TsdFrame(t=np.array([]), d=np.empty((0, 2)), columns=["x", "y"])

        t_cat = np.concatenate(all_t)
        pos_cat = np.vstack(all_pos)
        if pos_cat.shape[1] == 3:
            cols = ["x", "y", "hd"]
        elif pos_cat.shape[1] == 2:
            cols = ["x", "y"]
        else:
            cols = [f"dim_{i}" for i in range(pos_cat.shape[1])]

        return nap.TsdFrame(t=t_cat, d=pos_cat, columns=cols)

    def get_geometry(self) -> RecordingGeometry:
        rec = self.load_recording()
        ch_groups_prop = rec.get_property("group")
        sr = float(rec.get_sampling_frequency())

        unique_groups = sorted(g for g in np.unique(ch_groups_prop) if g >= 0)
        channel_groups = [
            np.where(ch_groups_prop == g)[0].tolist() for g in unique_groups
        ]
        return RecordingGeometry(
            n_groups=len(channel_groups),
            n_channels_per_group=[len(g) for g in channel_groups],
            channel_groups=channel_groups,
            sampling_frequency=sr,
        )

    def get_session_intervals(self) -> Dict[str, nap.IntervalSet]:
        if not self._session_intervals:
            self.load_recording()
        return dict(self._session_intervals)


# ---------------------------------------------------------------------------
# 3. Auto-Detection Factory
# ---------------------------------------------------------------------------
def auto_detect_adapter(
    data_path: Union[str, Path],
    dataset_format: str = "auto",
    session_mode: str = "auto",
    **kwargs,
) -> DatasetAdapter:
    """
    Automatically selects the right adapter while keeping MOBS as the default
    whenever nnBehavior.mat (or MOBS legacy layout) is detected.
    """
    p = Path(data_path)
    fmt = dataset_format.lower()

    if fmt == "mobs":
        return MobsLegacyAdapter(p)
    if fmt in ("hc2", "hc-2", "hc3", "hc-3", "neuroscope"):
        return NeuroscopeAdapter(p, session_mode=session_mode, **kwargs)

    # Auto-detection heuristics
    mobs_markers = (
        "nnBehavior.mat",
        "behavResources.mat",
        "ExpeInfo.mat",
        "SpikeData.mat",
    )
    if any((p / f).exists() for f in mobs_markers):
        return MobsLegacyAdapter(p)
    if (
        list(p.glob("*.dat"))
        or list(p.glob("*/*.dat"))
        or list(p.glob("*.whl"))
        or list(p.glob("*/*.whl"))
    ):
        return NeuroscopeAdapter(p, session_mode=session_mode, **kwargs)
    return MobsLegacyAdapter(p)

    # Default fallback to legacy MOBS for full retro-compatibility
    return MobsLegacyAdapter(p)
