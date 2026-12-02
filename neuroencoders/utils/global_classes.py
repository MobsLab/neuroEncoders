"""
This module contains the Project, DataHelper and Params classes, which are used to manage the data and behavior of the experiment.
The Project class is used to store the paths of the project, while the DataHelper class is used to detect and describe the main properties of the signal and behavior. The Params class is used to store the parameters of the experiment, such as the number of channels, the sampling rate, and the list of channels.
It also provides methods to compute the true target of interest, the distance to the wall, and the reference and xy coordinates.
"""

from __future__ import annotations

# Load libs
import copy
import glob
import json

# Load custom code
import os
import tempfile

os.environ.setdefault(
    "TF_CPP_MIN_LOG_LEVEL", "2"
)  # 0=all, 1=no Info, 2=no Warnings, 3=no Errors
import os
import os.path
import warnings
from datetime import date
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple
from warnings import warn

import dill as pickle

# import matplotlib as mplt
# mplt.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tables
from matplotlib.patches import Rectangle
from pynapple import (
    IntervalSet,
    Ts,
    TsGroup,
    Tsd,
    TsdFrame,
    compute_perievent,
    compute_tuning_curves,
)
from scipy.ndimage import gaussian_filter1d
from shapely import MultiPoint, Polygon
from statannotations.Annotator import Annotator

from neuroencoders.importData import epochs_management as ep
from neuroencoders.importData.adapters import (
    DatasetAdapter,
    MobsLegacyAdapter,
    auto_detect_adapter,
)
from neuroencoders.importData.epochs_management import intervalset_to_array
from neuroencoders.importData.rawdata_parser import get_behavior, get_params
from neuroencoders.utils.management import get_git_info
from neuroencoders.utils.wrappers import LazySleepScoring, PicklableMemmap

if TYPE_CHECKING:
    from neuroencoders.utils.MOBS_Functions import Mouse_Results
from neuroencoders.utils.viz_params import (
    MIDDLE_COLOR,
    SAFEFAR_COLOR,
    SAFE_CENTER_COLOR,
    SAFE_COLOR,
    SHOCKFAR_COLOR,
    SHOCK_CENTER_COLOR,
    SHOCK_COLOR,
)

MAZE_COORDS = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 1],
        [1, 0],
        [0.65, 0],
        [0.65, 0.75],
        [0.35, 0.75],
        [0.35, 0],
        [0, 0],
    ]
)
# ZONEDEF = np.array(
#     [
#         [[0, 0.35], [0, 0.43]],  # shock
#         [[0, 0.35], [0.43, 1]],  # shock center
#         [[0.35, 0.65], [0.75, 1]],  # center
#         [[0.65, 1], [0.43, 1]],  # safe center
#         [[0.65, 1], [0, 0.43]],  # safe
#     ]
# )
# ZONELABELS = ["Shock", "ShockCenter", "Center", "SafeCenter", "Safe"]

# TODO: switch to 7-zone maze

ZONEDEF = np.array(
    [
        [[0, 0.35], [0, 0.4]],
        [[0, 0.35], [0.4, 0.75]],
        [[0, 0.35], [0.75, 1]],
        [[0.35, 0.65], [0.75, 1]],
        [[0.65, 1], [0.75, 1]],
        [[0.65, 1], [0.4, 0.75]],
        [[0.65, 1], [0, 0.4]],
    ]
)
ZONELABELS = [
    "Shock",
    "ShockCenter",
    "ShockFar",
    "Center",
    "SafeFar",
    "SafeCenter",
    "Safe",
]

ZONE_COLORS = {
    "Shock": SHOCK_COLOR,  # Hot Pink
    "ShockCenter": SHOCK_CENTER_COLOR,  # Orchid
    "Center": MIDDLE_COLOR,  # Lavender
    "SafeCenter": SAFE_CENTER_COLOR,  # Periwinkle
    "Safe": SAFE_COLOR,  # Cornflower Blue
    "ShockFar": SHOCKFAR_COLOR,  # Dark Pink
    "SafeFar": SAFEFAR_COLOR,  # Dark Blue
}

DEFAULT_GRIDSIZE = (20, 20)

MIN_LIN_SPEED = 0.05
MAX_LIN_SPEED = 0.35

PHASE_MAPPING = {
    "training": 0,
    "pre": 1,
    "full_pre": 2,
    "cond": 3,
    "post": 4,
    "extinct": 5,
}


# Helper function to check if a position is in a zone
def is_in_zone(pos, zone_def):
    x_min, x_max = zone_def[0]
    y_min, y_max = zone_def[1]
    return (
        (pos[:, 0] >= x_min)
        & (pos[:, 0] <= x_max)
        & (pos[:, 1] >= y_min)
        & (pos[:, 1] <= y_max)
    )


def get_max_nb_spikes(windowSizeMS):
    """
    Based on empirical observations, this function returns the maximum number of spikes that can be expected in a given window size (in milliseconds).
    This will be used to set the sequence length of the transformer in the ANN.
    """
    if isinstance(windowSizeMS, str):
        windowSizeMS = int(windowSizeMS)
    if isinstance(windowSizeMS, list):
        windowSizeMS = max(windowSizeMS)

    if not isinstance(windowSizeMS, int):
        raise ValueError("windowSizeMS must be an integer or a list of integers")

    # All values are strict multiples of 32 for optimal Tensor Core VRAM alignment
    if windowSizeMS >= 504:
        max_nb_spikes = 1120  # 32 * 35
    elif windowSizeMS >= 252:
        max_nb_spikes = 640  # 32 * 20
    elif windowSizeMS >= 108:
        max_nb_spikes = 320  # 32 * 10
    elif windowSizeMS >= 36:
        max_nb_spikes = 128  # 32 * 4
    else:
        raise NotImplementedError("windowSizeMS must be at least 36 ms")

    return max_nb_spikes


class Project:
    """
    Class to store the paths of the project.
    xmlPath: path to the xml find
    datPath: path to the dat file
    jsonPath: path to the json file with the Julia thresholds and the graph
    nameExp: name of the experiment, defaults to "Network"
    windowSize: size of the window in seconds, defaults to 0.036
    """

    def __init__(self, xmlPath, *args, **kwargs):
        # datPath="", jsonPath=None, nameExp="Network", windowSize=0.036
        datPath = kwargs.get("datPath", "")
        jsonPath = kwargs.get("jsonPath", None)
        nameExp = kwargs.get("nameExp", "Network")

        # check whether we received windowSize or windowSizeMS
        if "windowSizeMS" in kwargs:
            warn(
                "Using windowSizeMS argument is deprecated, please use windowSize instead."
            )
            windowSize = kwargs["windowSizeMS"] / 1000.0
        else:
            # if not, we use the windowSize argument
            windowSize = kwargs.get("windowSize", None)
            if windowSize is None:
                raise ValueError(
                    f"You must provide either windowSize or windowSizeMS as an argument. Got {args} and {kwargs} instead."
                )

        # Basic names
        if xmlPath[-3:] != "xml":
            if os.path.isfile(xmlPath[:-3] + "xml"):
                xmlPath = xmlPath[:-3] + "xml"
            else:
                raise ValueError(f"the path {xmlPath} doesn't match a .xml file")
        self.xml = xmlPath
        self.baseName = xmlPath[:-4]
        if datPath == "":
            self.dat = self.baseName + ".dat"
        else:
            self.dat = datPath
        self.fil = self.dat[:-4] + ".fil"

        # Folders
        def findFolder(path: str) -> str:
            return path if path[-1] == "/" or len(path) == 0 else findFolder(path[:-1])

        self.folder = findFolder(self.dat)
        self.dataPath = os.path.join(self.folder, "dataset")
        # Allows change at every experiment
        self.experimentPath = os.path.join(
            self.folder, nameExp
        )  # replaces self.resultsPath
        self.folderResult = os.path.join(self.experimentPath, "results")
        self.folderResultSleep = os.path.join(self.experimentPath, "results_Sleep")
        self.windowSize = windowSize
        self.windowSizeMS = int(windowSize * 1000)  # in ms
        # Create dirs if don't exist
        if not os.path.isdir(self.dataPath):
            os.makedirs(self.dataPath)
        if not os.path.isdir(self.experimentPath):
            os.makedirs(self.experimentPath)
        if not os.path.isdir(self.folderResult):
            os.makedirs(self.folderResult)
        # Json
        if jsonPath is None:
            self.json = self.baseName + ".json"
            self.graph = os.path.join(self.folder, nameExp, "models")
        else:
            print("using file:", jsonPath)
            self.json = jsonPath
            self.thresholds, self.graph = self.getThresholdsAndGraph()
            self.graphChkP = self.graph + "/cp.ckpt"

    # Functions
    def clu(self, g):
        return self.baseName + ".clu." + str(g + 1)

    def res(self, g):
        return self.baseName + ".res." + str(g + 1)

    def spk(self, g):
        return self.baseName + ".spk." + str(g + 1)

    def pos(self, g):
        return self.folder + "dataset/pos." + str(g + 1) + ".npz"

    def getThresholdsAndGraph(self):
        import json

        with open(self.json, "r") as f:
            info = json.loads(f.read())
        return [
            [
                abs(info[d][f])
                for f in ["threshold" + str(c) for c in range(info[d]["nChannels"])]
            ]
            for d in ["group" + str(g) for g in range(info["nGroups"])]
        ], info["encodingPrefix"]

    def __str__(self):
        return (
            f"{'M' + os.path.basename(os.path.dirname(self.baseName)):=^50}\n"
            f"windowSize={self.windowSize}\n"
            f"xmlPath={self.xml}\n"
            f"datPath={os.path.basename(self.dat)}\n"
            f"jsonPath={os.path.basename(self.json)}\n"
            f"nameExp={os.path.basename(self.experimentPath)}\n"
            f"folderResults={os.path.basename(self.folderResult)}\n"
            f"\n{'=' * 50}"
        )

    def __repr__(self):
        return (
            f"{'M' + os.path.basename(os.path.dirname(self.baseName)):=^50}\n"
            f"windowSize={self.windowSize}\n"
            f"Project(xmlPath={self.xml}, datPath={os.path.basename(self.dat)}, jsonPath={os.path.basename(self.json)}, "
            f"nameExp={os.path.basename(self.experimentPath)}, folderResult={os.path.basename(self.folderResult)})\n"
            f"\n{'=' * 50}"
        )

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except (IsADirectoryError, FileNotFoundError, EOFError):
            with open(os.path.join(path, "Project_108.pkl"), "rb") as f:
                return pickle.load(f)

    def get_config(self):
        return {
            "xmlPath": self.xml,
            "datPath": self.dat,
            "jsonPath": self.json,
            "nameExp": os.path.basename(self.experimentPath),
            "windowSize": self.windowSize,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class DataHelper(Project):
    """
        A class to detect and describe the main properties on the signal and behavior
        args:
        - xmlPath: the xmlPath that will inherit an Object containing the path to the data (xml & dat)
        - mode: the argument of the neuroEncoder command
        - target: the target of the experiment, can be "pos", "lin", "linear", "LinAndThigmo", "linAndThigmo", "direction", or "Direction"
    - nameExp: the name of the experiment, defaults to "Network"

    """

    _skip_new = False

    def __new__(
        cls,
        xmlPath: Optional[str] = None,
        mode: Optional[str] = None,
        target: Optional[str] = None,
        *args,
        load_path: Optional[str] = None,
        **kwargs,
    ):
        if cls._skip_new:
            return super().__new__(cls)

        # Handle positional arguments
        if xmlPath is None and len(args) >= 3:
            xmlPath, mode, target = args[0], args[1], args[2]
            args = args[3:]
        elif xmlPath is not None and mode is None and len(args) >= 2:
            mode, target = args[0], args[1]
            args = args[2:]
        elif (
            xmlPath is not None
            and mode is not None
            and target is None
            and len(args) >= 1
        ):
            target = args[0]
            args = args[1:]

        phase = kwargs.get("phase", None)  # remove from the kwargs
        suffix = f"_{phase}" if phase is not None else ""

        if load_path is None:
            if xmlPath is not None and kwargs.get("nameExp", None) is not None:
                load_path = os.path.join(
                    os.path.dirname(xmlPath),
                    kwargs["nameExp"],
                    f"DataHelper{suffix}.pkl",
                )
            else:
                return super().__new__(cls)
        if os.path.isfile(load_path) and kwargs.pop("load_at_init", True):
            obj = cls.load(load_path)
            if target is None:
                raise ValueError(
                    "target must be provided when loading a DataHelper object"
                )
            if (
                ("_loaded_from_pickle" in dir(obj))
                and (
                    obj.target.lower() == target.lower()
                    or target.lower()
                    == "pos"  # prepare for bayesian decoding where target can change (pos by default)
                )
            ):
                print(f"Loading DataHelper from {load_path}")
                # if loaded successfully, return the object, simply changing old_positions by positions
                if hasattr(obj, "old_positions"):
                    obj.positions = obj.old_positions
                if "old_positions" in obj.fullBehavior:
                    obj.fullBehavior["Positions"] = obj.fullBehavior["old_positions"]
                return obj
            else:
                raise ValueError(
                    f"""DataHelper load failed, incompatible target or not loaded from pickle
                    You didn't fulfill one the required arguments:
                    - was loaded from pickle :{("_loaded_from_pickle" in dir(obj))}
                    AND
                        (
                        - same targets : {obj.target.lower() == target.lower()}
                        OR
                        - or target is simplypos : {target.lower() == "pos"}
                        )
                    """
                )
        return super().__new__(cls)

    def __init__(
        self,
        xmlPath: Optional[str] = None,
        mode: Optional[str] = None,
        target: Optional[str] = None,
        *args,
        dataset_format: str = "auto",
        session_mode: str = "auto",
        adapter: Optional[DatasetAdapter] = None,
        epochs: Optional[List[Tuple[float, float]]] = None,
        **kwargs,
    ):
        """
        Initializes the DataHelper object.

        Args:
        --------

        - xmlPath: should be a xmlPath to instantiate a Project object.
        - mode: the mode of the experiment, can be "ann", "bayes", "compare", or "decode".
        - target: the target of the experiment, can be "pos", "lin", "linear", "LinAndThigmo", "linAndThigmo", "direction", or "Direction".
        - *args: additional positional arguments to pass to the Project constructor.
        - **kwargs: additional keyword arguments to pass to the Project constructor.
            - phase: the phase of the experiment, can be "pre", "preNoHab", "hab", "cond", "post", "extinction"... or None.
            - force_ref: whether to force the computation of the reference and xy coordinates, even if they are already saved.
        """
        if getattr(self, "_loaded_from_pickle", False):
            return

        # Handle positional arguments
        if xmlPath is None and len(args) >= 3:
            xmlPath, mode, target = args[0], args[1], args[2]
            args = args[3:]
        elif xmlPath is not None and mode is None and len(args) >= 2:
            mode, target = args[0], args[1]
            args = args[2:]
        elif (
            xmlPath is not None
            and mode is not None
            and target is None
            and len(args) >= 1
        ):
            target = args[0]
            args = args[1:]

        self.mode = mode
        self.target = target
        self.phase = kwargs.get("phase", None)  # remove from the kwargs
        self.force_ref = kwargs.get("force_ref", False)
        self.isPredLoss = kwargs.get("isPredLoss", False)
        self._lazy_cache: Dict[Tuple[str, str], object] = {}

        # LEGACY: old called directly called Project object in the init
        if isinstance(xmlPath, Project):
            xmlPath = xmlPath.xml
            warn(
                "You are using a legacy version of DataHelper, please use the new version with xmlPath as a string."
            )

        super().__init__(xmlPath, *args, **kwargs)

        self.suffix = f"_{self.phase}" if self.phase is not None else ""

        self.list_channels, self.samplingRate, self.nChannels = get_params(self.xml)
        self.adapter = adapter
        if self.adapter is not None and not isinstance(self.adapter, MobsLegacyAdapter):
            beh = self.adapter.load_behavior()
            beh_vals = np.asarray(beh.values, dtype=np.float32)
            if beh_vals.ndim == 1:
                beh_vals = beh_vals[:, None]
            n_pos_cols = (
                min(2, beh_vals.shape[1])
                if beh_vals.ndim == 2 and beh_vals.shape[1] > 0
                else 0
            )
            pos_2d = (
                beh_vals[:, :n_pos_cols].copy()
                if n_pos_cols > 0
                else np.empty((len(beh.t), 0), dtype=np.float32)
            )
            hd = beh.values[:, 2:3] if beh.values.shape[1] >= 3 else None
            if (
                hd is not None
                and self.target
                and "headdirection" in self.target.lower()
            ):
                pos_target = np.hstack([pos_2d, hd])
            else:
                pos_target = pos_2d

            train_ep = (
                intervalset_to_array(epochs["train"])
                if isinstance(epochs, dict) and "train" in epochs
                else np.empty((0, 2))
            )
            test_ep = (
                intervalset_to_array(epochs["test"])
                if isinstance(epochs, dict) and "test" in epochs
                else np.empty((0, 2))
            )
            valid_pos = (
                ~np.any(np.isnan(pos_2d), axis=1)
                if pos_2d.size > 0
                else np.zeros(len(beh.t), dtype=bool)
            )
            self.fullBehavior = {
                "Positions": pos_target.copy(),
                "old_positions": pos_2d.copy(),
                "positionTime": np.asarray(beh.t)[:, None],
                "HeadDirection": beh_vals[:, 2:3] if beh_vals.shape[1] >= 3 else None,
                "Times": {
                    "trainEpochs": train_ep,
                    "testEpochs": test_ep,
                    "speedFilter": valid_pos,
                },
            }
            self.positions = self.fullBehavior["Positions"]
            self.old_positions = self.fullBehavior["Positions"]
            self.positionTime = self.fullBehavior["positionTime"]
        else:
            # Legacy MOBS path
            self.fullBehavior = get_behavior(
                self.folder,
                phase=self.phase,
                getfilterSpeed=self.mode != "decode",
                decode=self.mode == "decode",
            )
            self.positions = self.fullBehavior["Positions"]
            self.positionTime = self.fullBehavior["positionTime"]

        pos_time_flat = np.asarray(self.positionTime).ravel()
        if pos_time_flat.size > 0:
            self.stopTime = float(pos_time_flat[-1])
        else:
            rec = self.adapter.load_recording() if self.adapter is not None else None
            if rec is not None and getattr(self, "samplingRate", None):
                self.stopTime = float(rec.get_num_frames()) / float(self.samplingRate)
            else:
                self.stopTime = 0.0
        if (
            not self.isPredLoss
            and len(self.fullBehavior["Times"].get("lossPredSetEpochs", [])) > 0
        ):
            self.fullBehavior["Times"]["old_trainEpochs"] = self.fullBehavior["Times"][
                "trainEpochs"
            ].copy()
            self.fullBehavior["Times"]["trainEpochs"] = np.concatenate(
                (
                    self.fullBehavior["Times"]["trainEpochs"],
                    self.fullBehavior["Times"].get("lossPredSetEpochs", []),
                )
            )
            print(
                "extending trainEpochs with lossPredSetEpochs as you're not using predLoss"
            )

        self.lower_x = 0.35
        self.upper_x = 0.65
        self.ylim = 0.75
        self.fix_tracking()
        self.get_maze_limits()
        self._define_maze_zones()
        try:
            self._get_ref_and_xy(phase=self.phase, force=self.force_ref)
            self.get_freeze_epochs()
            self.get_ripples_epochs()
            self.get_stim_epochs()
            self._compute_zone_epochs()
        except Exception as e:
            warn(f"Error in DataHelper initialization: {e}")

        if self.adapter is None and self.dataPath is not None:
            try:
                self.adapter = auto_detect_adapter(
                    self.dataPath,
                    dataset_format=dataset_format,
                    session_mode=session_mode,
                )
            except FileNotFoundError:
                self.adapter = None

        if self.adapter is not None:
            self._sync_geometry_from_adapter()

    def _sync_geometry_from_adapter(self):
        """Auto-populate nGroups, nChannelsPerGroup, and channelGroups."""
        geom = self.adapter.get_geometry()
        self._adapter_geometry = geom
        self.list_channels = geom.channel_groups
        self.maxChannelsPerGroup = geom.max_channels_per_group
        self.samplingRate = geom.sampling_frequency

    @classmethod
    def load(cls, path: str, phase: Optional[str] = None):
        cls._skip_new = True
        suffix = f"_{phase}" if phase is not None else ""
        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
        except (IsADirectoryError, FileNotFoundError, EOFError):
            with open(os.path.join(path, f"DataHelper{suffix}.pkl"), "rb") as f:
                obj = pickle.load(f)
        finally:
            cls._skip_new = False
        setattr(obj, "_loaded_from_pickle", True)
        return obj

    def fix_tracking(self, quantile_threshold=0.995):
        """
        Robustly scales positions to [0, 1] using percentiles to handle outliers
        and ensures the 'bottom' starts at 0.
        """
        session_pos = (
            self.positions[:, :2]
            if not hasattr(self, "old_positions")
            else self.old_positions[:, :2]
        )

        # 1. Identify the 'corners' using quantiles instead of absolute min/max
        # This ignores 0.5% of extreme tracking jumps (artifacts)
        min_pos = np.nanquantile(session_pos, 1 - quantile_threshold, axis=0)
        max_pos = np.nanquantile(session_pos, quantile_threshold, axis=0)

        # 2. Shift to 0,0
        shifted_pos = session_pos - min_pos

        # 3. Scale to 1.0 (using the new adjusted max)
        new_range = max_pos - min_pos

        # Avoid division by zero
        new_range[new_range == 0] = 1.0

        normalized_pos = shifted_pos / new_range

        # 4. Hard-clip to [0, 1] to keep everything inside the box
        normalized_pos = np.clip(normalized_pos, 0, 1)

        self.positions[:, :2] = normalized_pos
        if hasattr(self, "old_positions"):
            self.old_positions[:, :2] = normalized_pos

        self.fullBehavior["Positions"] = self.positions

    def nGroups(self):
        """
        Returns the number of **spike** groups (visually, neurons are spiking) of channels by looking
        at the list of channels in the .xml file.
        """
        return len(self.list_channels)

    def numChannelsPerGroup(self):
        """
        Returns the number of channels per "spiking" group by looking at the list of channels in the .xml file.
        """
        return [len(self.list_channels[n]) for n in range(self.nGroups())]

    def maxPos(self):
        """
        Returns the maximum position (in the position dimensions) of the animal by looking at the positions array.
        """

        maxPos = np.max(
            self.positions[
                np.logical_not(np.isnan(np.sum(self.positions, axis=1))), :2
            ],
            axis=0,
        )
        return maxPos if self.mode != "decode" else 1

    def dim_output(self):
        """
        Returns the number of output features by looking at the number of columns in the positions array.
        """
        return self.positions.shape[1]

    def getThresholds(self):
        idx = 0
        nestedThresholds = []
        for group in range(len(self.list_channels)):
            temp = []
            for channel in range(len(self.list_channels[group])):
                temp.append(self.thresholds[idx])
                idx += 1
            nestedThresholds.append(temp)
        return nestedThresholds

    def setThresholds(self, thresholds):
        assert [len(d) for d in thresholds] == [len(s) for s in self.list_channels]
        self.thresholds = [i for d in thresholds for i in d]

    def force_speed_mask(self, min_speed, max_speed, fix_speed=False, l_function=None):
        """
            Force a speed mask on the positions by looking at the speed array and the position time array, and excluding freeze epochs.

        Args:
            - min_speed: the minimum speed to include in the mask
            - max_speed: the maximum speed to include in the mask
            - fix_speed: whether to fix speed array by recomputing it from positions and applying median filtering to remove tracking artifacts (default: False)

        Returns:
            - the speed mask that was applied to the positions, stored in self.fullBehavior["Times"]["speedFilter"]
        """
        from neuroencoders.importData.epochs_management import inEpochsMask

        if not fix_speed:
            speed = self.fullBehavior["Speed"][:, 0]
        else:
            speed = self.recompute_speed(l_function=l_function)

        pos_time = self.fullBehavior["positionTime"][:, 0]
        freeze_epochs = self.get_freeze_epochs()

        if speed.shape[0] == pos_time.shape[0] - 1:
            speed = np.concatenate([[speed[0]], speed])

        window_len = 6
        s = np.r_[
            speed[window_len - 1 : 0 : -1],
            speed,
            speed[-2 : -window_len - 1 : -1],
        ]
        w = np.hamming(window_len)
        smoothed_speed = np.convolve(w / w.sum(), s, mode="valid")[
            (window_len // 2 - 1) : -(window_len // 2)
        ]

        # Combine conditions to ensure we filter within [min_speed, max_speed] and exclude freeze epochs
        speed_range_mask = (smoothed_speed > min_speed) & (smoothed_speed < max_speed)

        if l_function is not None:
            _, lin_pos = l_function(self.fullBehavior["Positions"][:, :2])
            lin_pos = lin_pos.flatten()
            lin_speed = np.diff(lin_pos) / np.diff(pos_time)
            lin_speed = np.concatenate([[lin_speed[0]], lin_speed])
            smoothed_lin_speed = np.convolve(
                w / w.sum(),
                np.r_[
                    lin_speed[window_len - 1 : 0 : -1],
                    lin_speed,
                    lin_speed[-2 : -window_len - 1 : -1],
                ],
                mode="valid",
            )[(window_len // 2 - 1) : -(window_len // 2)]
            speed_mask_lin = (np.abs(smoothed_lin_speed) > MIN_LIN_SPEED) & (
                np.abs(smoothed_lin_speed) < MAX_LIN_SPEED
            )
            speed_range_mask = speed_mask_lin
            speed_range_mask = speed_range_mask & (smoothed_speed < max_speed)
            print(
                "using linear speed mask with min 0.03 and max 0.35 for the linear speed, and max "
            )

        freeze_excluded_mask = ~inEpochsMask(pos_time, freeze_epochs)
        self.fullBehavior["Times"]["speedFilter"] = (
            speed_range_mask & freeze_excluded_mask
        )
        print(f"forced speed filter with min {min_speed} and max {max_speed}")

    def recompute_speed(self, add_to_fullBehavior=False, l_function=None):
        from neuroencoders.resultAnalysis.print_results import EC

        x_raw = self.fullBehavior["Positions"][:, 0] * EC[0]
        y_raw = self.fullBehavior["Positions"][:, 1] * EC[1]
        t = self.fullBehavior["positionTime"].flatten()

        df = pd.DataFrame({"x": x_raw, "y": y_raw, "t": t})
        df = df.interpolate(method="nearest", limit=2)
        dist = np.sqrt(df["x"].diff() ** 2 + df["y"].diff() ** 2)
        dt = df["t"].diff()
        raw_speed = dist / dt

        not_allowed = raw_speed > 75
        too_fast = (df["x"].diff().abs().values > 0.25) | (
            df["y"].diff().abs().values > 0.25
        )
        not_allowed = not_allowed | too_fast

        if l_function is not None:
            _, lin_pos = l_function(self.fullBehavior["Positions"][:, :2])
            lin_pos = lin_pos.flatten()
            df["lin_pos"] = lin_pos
            lin_speed = df["lin_pos"].diff() / dt
            not_allowed = not_allowed | (np.abs(lin_speed) > 0.15)

        df.loc[not_allowed, ["x", "y"]] = np.nan
        df["x_clean"] = df["x"].rolling(window=5, center=True, min_periods=1).median()
        df["y_clean"] = df["y"].rolling(window=5, center=True, min_periods=1).median()

        df["dx"] = df["x_clean"].diff()
        df["dy"] = df["y_clean"].diff()
        df["dt"] = df["t"].diff()

        df["final_speed"] = np.sqrt(df["dx"] ** 2 + df["dy"] ** 2) / df["dt"]

        inst_speed = df["final_speed"].values
        if inst_speed.shape[0] == self.fullBehavior["Speed"].shape[0] - 1:
            inst_speed = np.concatenate([[inst_speed[0]], inst_speed])

        if add_to_fullBehavior:
            self.fullBehavior["Speed"] = inst_speed.reshape(-1, 1)

        return inst_speed

    def get_true_target(
        self,
        windowSizeMS: int = 108,
        l_function: Optional[Callable] = None,
        in_place: bool = False,
        show: bool = False,
        **kwargs,
    ) -> np.ndarray:
        """
        Returns the true target of interest by looking and modifying the positions array.

        Args:
        - windowSizeMS: the window size in milliseconds, defaults to 108 (for speed smoothing)
        - l_function: a function that takes a position and returns the linearized position
        - in_place: whether to modify the positions array in place
        - show: whether to show the distance to the wall
        - **kwargs: additional keyword arguments to pass to the l_function
            - speedMask : whether to use a speed mask to filter the positions based on speed (for AnimatedPositionPlotter only), defaults to False

        Returns:
        - the modified positions array
        - if in_place is True,the modified positions array will be found in the positions attribute of the object
        """

        if hasattr(self, "old_positions"):
            warn(
                "old_positions already exist,meaning you already ran the true target ! beware."
            )
            self.positions = self.old_positions

        if not hasattr(self, "l_function") and l_function is None:
            self.l_function = l_function
        elif hasattr(self, "l_function") and l_function is None:
            l_function = self.l_function

        if l_function is None:
            raise ValueError("l_function must be provided for linearization")

        self.get_maze_limits(show=False)

        if self.target == "pos":
            positions = self.positions

        elif self.target == "lin" or self.target == "linear":
            assert l_function is not None, (
                "l_function must be provided for linearization"
            )
            assert self.positions.shape[1] == 2, "positions must have 2 dimensions"
            _, positions = l_function(self.positions)
            positions = positions.reshape(-1)
            self.linearized = positions

        elif self.target.lower() == "linandthigmo":
            assert l_function is not None, (
                "l_function must be provided for linearization"
            )
            assert self.positions.shape[1] == 2, "positions must have 2 dimensions"
            _, positions = l_function(self.positions)
            self.linearized = positions.reshape(-1)
            thigmo = self.dist2wall(self.positions, show=show)
            positions = np.concatenate(
                (positions.reshape(-1, 1), thigmo.reshape(-1, 1)), axis=1
            )
        elif self.target.lower() == "linanddirection":
            assert l_function is not None, (
                "l_function must be provided for linearization"
            )
            assert self.positions.shape[1] == 2, "positions must have 2 dimensions"
            _, positions = l_function(self.positions)
            positions = positions.reshape(-1)
            self.linearized = positions
            self.direction = self._get_traveling_direction(positions)
            positions = np.concatenate(
                (positions.reshape(-1, 1), self.direction.reshape(-1, 1)), axis=1
            )

        elif self.target.lower() == "direction":
            _, positions = l_function(self.positions)
            positions = positions.reshape(-1)
            self.linearized = positions.reshape(-1)
            self.direction = self._get_traveling_direction(positions)
            positions = self.direction.reshape(-1, 1)
        elif self.target.lower() == "linandheaddirection":
            _, positions = l_function(self.positions)
            positions = positions.reshape(-1)
            self.linearized = positions.reshape(-1)
            self.head_direction = self._get_head_direction(self.positions)
            positions = np.concatenate(
                (positions.reshape(-1, 1), self.head_direction.reshape(-1, 1)),
                axis=1,
            )
        elif self.target.lower() == "linandspeed":
            _, positions = l_function(self.positions)
            positions = positions.reshape(-1)
            self.linearized = positions.reshape(-1)
            self.speed = self._get_speed(
                self.positions, interval=1 / (15 // windowSizeMS)
            )
            positions = np.concatenate(
                (positions.reshape(-1, 1), self.speed.reshape(-1, 1)), axis=1
            )
        elif self.target.lower() == "posanddirection":
            positions = self.positions
            self.direction = self._get_traveling_direction(self.positions)
            positions = np.concatenate(
                (positions.reshape(-1, 2), self.direction.reshape(-1, 1)), axis=1
            )
        elif self.target.lower() == "posandheaddirection":
            positions = self.positions
            self.head_direction = self._get_head_direction(self.positions)
            positions = np.concatenate(
                (positions.reshape(-1, 2), self.head_direction.reshape(-1, 1)), axis=1
            )
        elif self.target.lower() == "posanddirectionandthigmo":
            _, positions = l_function(self.positions)
            self.direction = self._get_traveling_direction(positions)
            thigmo = self.dist2wall(self.positions, show=show)
            positions = np.concatenate(
                (
                    self.positions.reshape(-1, 2),
                    self.direction.reshape(-1, 1),
                    thigmo.reshape(-1, 1),
                ),
                axis=1,
            )
        elif self.target.lower() == "posandheaddirectionandthigmo":
            positions = self.positions
            self.head_direction = self._get_head_direction(self.positions)
            thigmo = self.dist2wall(self.positions, show=show)
            positions = np.concatenate(
                (
                    positions.reshape(-1, 2),
                    self.head_direction.reshape(-1, 1),
                    thigmo.reshape(-1, 1),
                ),
                axis=1,
            )
        elif self.target.lower() == "posandspeed":
            positions = self.positions
            self.speed = self._get_speed(self.positions, interval=1 / (15))
            positions = np.concatenate(
                (positions.reshape(-1, 2), self.speed.reshape(-1, 1)), axis=1
            )
        elif self.target.lower() == "posandheaddirectionandspeed":
            positions = self.positions
            self.head_direction = self._get_head_direction(self.positions)
            self.speed = self._get_speed(self.positions, interval=1 / (15))
            positions = np.concatenate(
                (
                    positions.reshape(-1, 2),
                    self.head_direction.reshape(-1, 1),
                    self.speed.reshape(-1, 1),
                ),
                axis=1,
            )
        else:
            raise ValueError(
                f"target {self.target} not recognized. Please use 'pos', 'lin', 'linear', 'LinAndThigmo', 'linAndThigmo', 'direction', 'Direction', 'linAndDirection', 'linAndHeadDirection', 'linAndSpeed', 'posAndDirection', 'posAndHeadDirection', 'posAndDirectionAndThigmo', 'posAndHeadDirectionAndThigmo', 'posAndSpeed', or 'posAndHeadDirectionAndSpeed'"
            )

        if show:
            from neuroencoders.importData.gui_elements import AnimatedPositionPlotter

            data_helper = copy.deepcopy(self)
            data_helper.old_positions = data_helper.positions
            data_helper.positions = positions
            data_helper.fullBehavior["old_positions"] = data_helper.old_positions
            data_helper.fullBehavior["Positions"] = positions

            plotter = AnimatedPositionPlotter(
                data_helper=data_helper,
                trail_length=40,
                l_function=l_function,
                linear_position_mode=True,
                positions_from_NN=data_helper.old_positions[:, :2],
                prediction_time=data_helper.fullBehavior["positionTime"],
                posIndex=np.arange(positions.shape[0]),
                linearized_true=data_helper.positions[:, 0]
                if "lin" in self.target.lower()
                else None,
                **kwargs,
            )
            plotter.show(interval=kwargs.get("frame_interval", 1), **kwargs)

        if in_place:
            if not hasattr(self, "old_positions"):
                self.old_positions = self.positions
            self.positions = positions
            self.fullBehavior["old_positions"] = self.old_positions
            self.fullBehavior["Positions"] = positions

        return positions

    def dist2wall(self, positions, show=False):
        """
        Calculate the distance to the wall for each position.

        Parameters
        ----------
        positions : np.ndarray
            Array of positions with shape (n_samples, 2).
        show : bool, optional

        Returns
        -------
        dist_to_wall : np.ndarray
            Array of distances to the wall with shape (n_samples,).
        """
        assert positions.shape[1] == 2, "positions must have 2 dimensions"

        self.get_maze_limits(show=show)
        self.create_polygon()
        boundary = self.polygon.boundary
        self.shapePoints = MultiPoint(positions)
        dist_to_wall = np.array(
            [point.distance(boundary) for point in list(self.shapePoints.geoms)]
        )
        dist_to_wall = np.clip(
            dist_to_wall, 0, max(1 - self.upper_x, self.lower_x, 1 - self.ylim) / 2
        )
        self.thigmo = dist_to_wall
        return dist_to_wall

    def compute_distance_weighted_thigmo(
        self, positions, max_dist: Optional[float] = None, verbose: bool = False
    ):
        # 1. Fetch distances using your existing Shapely boundary function
        dist_to_wall = self.dist2wall(positions)
        if not max_dist:
            max_dist = max(self.lower_x, 1 - self.upper_x, 1 - self.ylim) / 2
            if verbose:
                print(f"max_dist not provided, using default: {max_dist}")

        # Clean tracking dropouts
        valid_mask = ~np.isnan(dist_to_wall) & ~np.isinf(dist_to_wall)
        if not np.any(valid_mask):
            return np.nan

        return 1 - (np.nanmedian(dist_to_wall[valid_mask]) / max_dist)

    def get_maze_limits(self, show=False):
        """
        Returns the limits of the "allowed" maze.
        We assume the maze is a unit-square with a hole in the middle.

        """
        # First we make sure the maze is unit square
        # assert np.allclose(np.nanmin(self.positions), 0, atol=0.05)
        # assert np.allclose(np.nanmax(self.positions), 1, atol=0.05)
        try:
            positions = self.old_positions
        except AttributeError:
            positions = self.positions

        assert positions.shape[1] == 2, "positions must have 2 dimensions"

        train_ep = self.fullBehavior["Times"].get("trainEpochs", np.empty((0, 2)))
        test_ep = self.fullBehavior["Times"].get("testEpochs", np.empty((0, 2)))

        train_mask = (
            ep.inEpochsMask(self.positionTime, train_ep).flatten()
            if len(train_ep) > 0
            else np.zeros(len(positions), dtype=bool)
        )
        test_mask = (
            ep.inEpochsMask(self.positionTime, test_ep).flatten()
            if len(test_ep) > 0
            else np.zeros(len(positions), dtype=bool)
        )
        train_test_mask = np.logical_or(train_mask, test_mask)
        if train_test_mask.shape[0] == positions.shape[0] and np.any(train_test_mask):
            positions = positions[train_test_mask, :2]
        else:
            positions = positions[~np.any(np.isnan(positions[:, :2]), axis=1), :2]
        lower_left_mask = (positions[:, 1] < 0.75) & (positions[:, 0] < 0.5)
        lower_right_mask = (positions[:, 1] < 0.75) & (positions[:, 0] > 0.5)
        lower_left_positions_x = positions[lower_left_mask, 0]
        self.lower_x = (
            lower_left_positions_x.max()
            if lower_left_positions_x.size > 0 and lower_left_positions_x.max() < 0.37
            else MAZE_COORDS[4:8, 0].min()
        )
        lower_right_positions_x = positions[lower_right_mask, 0]
        self.upper_x = (
            lower_right_positions_x.min()
            if lower_right_positions_x.size > 0 and lower_right_positions_x.min() > 0.62
            else MAZE_COORDS[4:8, 0].max()
        )
        self.xlims = [self.lower_x, self.upper_x]

        y_mask = np.where(
            (positions[:, 0] > self.lower_x) & (positions[:, 0] < self.upper_x)
        )
        self.ylim = (
            positions[y_mask, 1].min()
            if len(positions[y_mask, 1]) > 0 and positions[y_mask, 1].min() > 0.7
            else MAZE_COORDS[4:8, 1].max()
        )
        self._define_maze_zones()
        if show:
            # plt.plot(positions[:, 0], positions[:, 1], "--.")
            plt.scatter(positions[:, 0], positions[:, 1], s=20, c="grey")
            plt.axvline(self.lower_x, 0, self.ylim, color="r")
            plt.axvline(self.upper_x, 0, self.ylim, color="r")
            plt.axhline(self.ylim, self.lower_x, self.upper_x, color="black")
            plt.xlim(0, 1)
            plt.ylim(0, 1)
            plt.tight_layout()
            plt.title(f"Maze limits for {self.folder}")
            plt.show(block=True)
        return (
            self.lower_x,
            self.upper_x,
        ), (self.ylim)

    def _define_maze_zones(self):
        """
        Defines the maze zones.
        """
        self.xlims = [self.lower_x, self.upper_x]
        self.ylim = self.ylim
        self.zone_height = 0.4

        self.maze_coords = [
            [0, 0],
            [0, 1],
            [1, 1],
            [1, 0],
            [self.upper_x, 0],
            [self.upper_x, self.ylim],
            [self.lower_x, self.ylim],
            [self.lower_x, 0],
            [0, 0],
        ]
        self.shock_zone = [
            [0, 0],
            [0, self.zone_height],
            [self.lower_x, self.zone_height],
            [self.lower_x, 0],
            [0, 0],
        ]

        self.safe_zone = [
            [self.upper_x, 0],
            [self.upper_x, self.zone_height],
            [1, self.zone_height],
            [1, 0],
            [0, 0],
        ]

        self.ZoneDef = [
            [[0, self.lower_x], [0, self.zone_height]],  # shock
            [[0, self.lower_x], [self.zone_height, self.ylim]],  # shock center
            [[0, self.lower_x], [self.ylim, 1]],  # shock FAR
            [[self.lower_x, self.upper_x], [self.ylim, 1]],  # center
            [[self.upper_x, 1], [self.ylim, 1]],  # safe FAR
            [[self.upper_x, 1], [self.zone_height, self.ylim]],  # safe center
            [[self.upper_x, 1], [0, self.zone_height]],  # safe
        ]
        self.ZoneLabels = ZONELABELS

        self.zone_colors = ZONE_COLORS
        self.shock_zone = np.array(self.shock_zone)
        self.safe_zone = np.array(self.safe_zone)
        self.maze_coords = np.array(self.maze_coords)
        self.create_polygon()

    def create_polygon(self, redo: bool = False):
        """
        Creates the polygon of the maze.
        """
        if hasattr(self, "polygon") and not redo:
            return

        self.polygon = Polygon(self.maze_coords)

    def create_zone_polygon_from_borders(self, zonedef):
        """
        Creates a polygon of a zone from its borders defined as [[x_min, x_max], [y_min, y_max]].
        """
        zone_polygon = Polygon(
            [
                [zonedef[0, 0], zonedef[1, 0]],
                [zonedef[0, 1], zonedef[1, 0]],
                [zonedef[0, 1], zonedef[1, 1]],
                [zonedef[0, 0], zonedef[1, 1]],
            ]
        )
        return zone_polygon

    def _get_ref_and_xy(
        self, phase=None, save=True, plot=False, force: bool = False, positions=None
    ):
        """
        Returns the reference and xy coordinates for the given SessionName.

        args:
        -----------
        - phase: the phase of the experiment. if it does not exist we will find for the closest match/first test.
        - save: whether to save the reference and xy coordinates in the nnBehavior.mat  and the fullBehavior.
        - plot: whether to plot the coordinates and the reference.
        - force: whether to force the computation of the reference and xy coordinates, even if they are already saved.
        - positions: the positions to use for the computation of the reference and xy coordinates. If None, it will use the positions from the fullBehavior.

        returns:
        -----------

        """
        if phase is None:
            phase = self.phase
        if "aligned_ref" in self.fullBehavior and not force:
            self.ref = self.fullBehavior["ref"]
            self.aligned_ref = self.fullBehavior["aligned_ref"]
            self.xyOutput = self.fullBehavior["xyOutput"]
            self.ratioIMAonREAL = self.fullBehavior["ratioIMAonREAL"]
            self.shock_zone_mask = self.fullBehavior["shock_zone_mask"]
            if plot:
                self._plot_coordinates_and_ref(normalized_positions=positions)
        elif (
            "ref" in self.fullBehavior and "aligned_ref" not in self.fullBehavior
        ) and not force:  # should not happen
            print("ref found but not aligned_ref")
            self.ref = self.fullBehavior["ref"]
            self.xyOutput = self.fullBehavior["xyOutput"]
            self.shock_zone_mask = self.fullBehavior["shock_zone_mask"]
            self.ratioIMAonREAL = self.fullBehavior["ratioIMAonREAL"]
            self.normalized_positions, self.aligned_ref = (
                self._transform_coordinates_and_image(positions=None)
            )
            if plot:
                self._plot_coordinates_and_ref(normalized_positions=positions)
        else:
            self._get_ref_and_xy_from_behavResources(phase=phase, save=save, plot=plot)
        # try to recover for plotting videos later
        if "M" in self.fullBehavior:
            self.TransformMatrix = self.fullBehavior["M"]
        if "outputSize" in self.fullBehavior:
            self.output_size = self.fullBehavior["outputSize"]

    def _get_ref_and_xy_from_behavResources(self, phase="Cond1", save=True, plot=False):
        """
        Returns the reference and xy coordinates for the given SessionName,
        starting from the behavResources.

        args:
        -----------
        - phase: the phase of the experiment  - if it does not exist we will find for the closest match/first test.
        - save: whether to save the reference and xy coordinates in the
        fullBehavior dictionary and the f"nnBehavior_{phase}"

        returns:
        -----------

        """
        filename = os.path.join(self.folder, "behavResources.mat")
        from scipy.io import loadmat

        f = loadmat(filename)
        if (
            "behavResources" in f
        ):  # handle single session case - eg small files or non concatenatedlab
            session_names = [
                sess[0] for sess in list(f["behavResources"]["SessionName"][0])
            ]
            if phase in session_names:
                idx = session_names.index(phase)
            else:
                if phase == "all":
                    pattern = "Cond"
                elif phase == "pre":
                    # Look for Pre sessions or Hab sessions
                    pattern = "pre"
                elif phase == "preNoHab":
                    pattern = "pre"
                elif phase == "hab":
                    pattern = "hab"
                elif phase == "cond":
                    pattern = "cond"
                elif phase == "post":
                    pattern = "post"
                elif phase == "postNoExtinction":
                    pattern = "post"
                else:
                    raise ValueError("phase must be one of pre, cond, post or all")
                # find the session names that contain the phase
                idx = [
                    i
                    for i, name in enumerate(session_names)
                    if pattern.lower() in name.lower() and "sleep" not in name.lower()
                ]
                print(
                    f"Using the first session that contains {phase}: {session_names[idx[0]]}"
                )
                idx = idx[0]
            root = f["behavResources"]
        else:
            idx = 0
            root = f

        try:
            idx_shock = list(root["ZoneLabels"][0][idx][0]).index("Shock")
            self.ref = root["ref"][0][idx]
            self.shock_zone_mask = root["Zone"][0][idx][0][idx_shock]
            Xdata = root["Xtsd"][0][idx][0][0][-2].flatten()
            Ydata = root["Ytsd"][0][idx][0][0][-2].flatten()
        except ValueError:
            idx_shock = list(root["ZoneLabels"][idx]).index("Shock")
            self.shock_zone_mask = root["Zone"][idx][idx_shock]
            self.ref = root["ref"]
            Xdata = root["Xtsd"][0][idx][-2].flatten()
            Ydata = root["Ytsd"][0][idx][-2].flatten()

        assert self.ref.shape == self.shock_zone_mask.shape
        self.ratioIMAonREAL = root["Ratio_IMAonREAL"][0][idx].flatten()[
            0
        ]  # only a digit

        positions = np.array([Xdata, Ydata]).T

        self.xyOutput, positions = self._get_XYOutput_morph_maze(
            positions, self.shock_zone_mask, self.ref, self.ratioIMAonREAL
        )

        self.normalized_positions, self.aligned_ref = (
            self._transform_coordinates_and_image(positions)
        )

        if plot:
            self._plot_coordinates_and_ref()

        if save:
            self.fullBehavior["ref"] = self.ref
            self.fullBehavior["xyOutput"] = self.xyOutput
            self.fullBehavior["ratioIMAonREAL"] = self.ratioIMAonREAL
            self.fullBehavior["shock_zone_mask"] = self.shock_zone_mask
            self.fullBehavior["aligned_ref"] = self.aligned_ref
            self.fullBehavior["M"] = self.TransformMatrix
            self.fullBehavior["outputSize"] = self.output_size

            # save theses infos in the nnBehavior file.
            file = os.path.join(self.folder, f"nnBehavior{self.suffix}.mat")
            with tables.open_file(file, "a") as nnBehavior:
                children = [c.name for c in nnBehavior.list_nodes("/behavior")]
                if "ref" in children:
                    nnBehavior.remove_node("/behavior", "ref")
                nnBehavior.create_array("/behavior", "ref", self.ref)
                if "xyOutput" in children:
                    nnBehavior.remove_node("/behavior", "xyOutput")
                nnBehavior.create_array("/behavior", "xyOutput", self.xyOutput)
                if "shock_zone" in children:
                    nnBehavior.remove_node("/behavior", "shock_zone")
                if "shock_zone_mask" in children:
                    nnBehavior.remove_node("/behavior", "shock_zone_mask")
                nnBehavior.create_array(
                    "/behavior", "shock_zone_mask", self.shock_zone_mask
                )
                if "aligned_ref" in children:
                    nnBehavior.remove_node("/behavior", "aligned_ref")
                nnBehavior.create_array("/behavior", "aligned_ref", self.aligned_ref)
                if "ratioIMAonREAL" in children:
                    nnBehavior.remove_node("/behavior", "ratioIMAonREAL")
                nnBehavior.create_array(
                    "/behavior", "ratioIMAonREAL", self.ratioIMAonREAL
                )
                if "M" in children:
                    nnBehavior.remove_node("/behavior", "M")
                nnBehavior.create_array("/behavior", "M", self.TransformMatrix)
                if "outputSize" in children:
                    nnBehavior.remove_node("/behavior", "outputSize")
                nnBehavior.create_array("/behavior", "outputSize", self.output_size)
                nnBehavior.flush()
                nnBehavior.close()

        return self.ref, self.xyOutput

    def _get_XYOutput_morph_maze(
        self, positions, shock_zone_mask, ref, Ratio_IMAonREAL
    ):
        """
        Morphs UMaze coordinates into a system with (0,0) as the bottom corner of the shock zone
        and the rest of the maze going from 0 to 1.

        Parameters:
            positions [Xtsd, Ytsd]: numpy array of positions
            shock_zone_mask: binary mask of the shock zone
            Ref: reference image of the maze
            Ratio_IMAonREAL: scaling factor between image and real-world coordinates

        Returns:
            XYOutput: user-defined or pre-defined coordinates
        """
        import skimage
        from cmcrameri import cm
        from matplotlib.widgets import Button, Slider

        regionprops = skimage.measure.regionprops

        fig, ax = plt.subplots()
        plt.subplots_adjust(bottom=0.25)
        positions = positions
        img = ax.imshow(ref, cmap=cm.batlow)
        # , extent = [positions[:,1].min(), positions[:,1].max(), positions[:,0].min(), positions[:,0].max()])
        scatter = ax.plot(
            positions[:, 1] * Ratio_IMAonREAL,
            positions[:, 0] * Ratio_IMAonREAL,
            color=[0.8, 0.8, 0.8],
        )[0]
        props = regionprops(shock_zone_mask.astype(int))
        centroid = props[0].centroid
        ax.plot(centroid[1], centroid[0], "r.", markersize=30)
        ax.plot(centroid[1], centroid[0], "w*", markersize=10)

        ax.set_title("Shock ext. corner - Safe ext. corner - Shock side far wall")

        # Add slider for colormap intensity
        ax_slider = plt.axes([0.2, 0.1, 0.65, 0.03])
        slider = Slider(
            ax_slider, "Intensity", np.min(ref), np.max(ref), valinit=np.max(ref)
        )

        # Add reset button
        ax_reset = plt.axes([0.8, 0.025, 0.1, 0.04])
        reset_button = Button(
            ax_reset, "Reset", color="lightgoldenrodyellow", hovercolor="0.975"
        )
        # Add rotate button
        ax_rotate = plt.axes([0.6, 0.025, 0.1, 0.04])
        rotate_button = Button(
            ax_rotate, "Rotate XY", color="lightgoldenrodyellow", hovercolor="0.975"
        )

        # Coordinates storage
        coords = []
        markers = []

        def update(val):
            img.set_clim(0, slider.val)
            fig.canvas.draw_idle()

        def reset(event):
            # Clear all markers
            for marker in markers:
                marker.remove()
            markers.clear()

            # Clear coordinates
            coords.clear()

            # Redraw canvas
            fig.canvas.draw_idle()

        def rotate_positions(event):
            # simply swap x and y axes
            positions[:, [0, 1]] = positions[:, [1, 0]]
            scatter.set_data(
                positions[:, 1] * Ratio_IMAonREAL,
                positions[:, 0] * Ratio_IMAonREAL,
            )
            fig.canvas.draw_idle()

        slider.on_changed(update)
        reset_button.on_clicked(reset)
        rotate_button.on_clicked(rotate_positions)

        # Restrict ginput to the plot area and add red stars
        def on_click(event):
            if event.inaxes == ax:  # Only register clicks inside the plot area
                coords.append((event.xdata, event.ydata))
                marker = ax.plot(event.xdata, event.ydata, "b+", markersize=10)[0]
                markers.append(marker)
                ax.plot(event.xdata, event.ydata, "b+", markersize=10)  # Add red star
                fig.canvas.draw_idle()
                if len(coords) == 3:  # Stop after 3 points
                    fig.canvas.mpl_disconnect(cid)
                    plt.close(fig)

        cid = fig.canvas.mpl_connect("button_press_event", on_click)
        plt.show(block=True)

        if len(coords) == 3:
            x, y = zip(*coords)
            XYOutput = np.array([y, x])
            plt.close(fig)
            return XYOutput, positions

    def _transform_coordinates_and_image(
        self,
        positions,
        reference_image=None,
        reference_points=None,
        ratio_ima_on_real=None,
    ):
        """
        Transform both positions and reference image to normalized [0,1]² space

        Args:
            positions: Array of shape (n, 2) containing (x, y) positions to transform
            reference_image: Numpy array of shape (320, 240) with values 0-1 representing the grayscale image
            reference_points: Array of shape (3, 2) containing reference points in camera space
                            in order: [0,0], [1,0], [0,1]
            ratio_ima_on_real: Scaling factor (optional)

        Returns:
            transformed_positions: Array of shape (n, 2) containing normalized positions
            transformed_image: The reference image transformed to match the normalized space
        """
        import cv2

        if reference_image is None:
            reference_image = self.ref.T
        if reference_points is None:
            reference_points = self.xyOutput.T
        if ratio_ima_on_real is None:
            ratio_ima_on_real = self.ratioIMAonREAL

        # Make sure reference image is in the right format
        if reference_image.max() <= 1.0:
            # Scale to 0-255 for better OpenCV handling
            reference_image_for_cv = (reference_image * 255).astype(np.uint8)
        else:
            reference_image_for_cv = reference_image.astype(np.uint8)

        self.reference_image_for_cv = reference_image_for_cv

        # Get source image dimensions
        h, w = reference_image.shape[:2]

        # Define source points (from camera tracking)
        src_pts = np.float32(
            [
                reference_points[0],  # [0,0] point
                reference_points[1],  # [1,0] point
                reference_points[2],  # [0,1] point
                [
                    reference_points[1][0]
                    + reference_points[2][0]
                    - reference_points[0][0],
                    reference_points[1][1]
                    + reference_points[2][1]
                    - reference_points[0][1],
                ],  # [1,1] point (computed)
            ]
        )

        # Create destination image size that preserves aspect ratio
        # Calculate width and height of the source quadrilateral
        width1 = np.linalg.norm(src_pts[1] - src_pts[0])
        width2 = np.linalg.norm(src_pts[3] - src_pts[2])
        height1 = np.linalg.norm(src_pts[2] - src_pts[0])
        height2 = np.linalg.norm(src_pts[3] - src_pts[1])

        # Average width and height
        avg_width = int((width1 + width2) / 2)
        avg_height = int((height1 + height2) / 2)

        # Define output size with a margin
        output_size = (avg_width, avg_height)
        self.output_size = output_size

        # Define destination points scaled to output size
        dst_pts = np.float32(
            [
                [0, 0],  # [0,0]
                [output_size[0] - 1, 0],  # [1,0]
                [0, output_size[1] - 1],  # [0,1]
                [output_size[0] - 1, output_size[1] - 1],  # [1,1]
            ]
        )

        # Calculate perspective transform matrix
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self.TransformMatrix = M

        # Apply perspective transformation to the image with appropriate flags
        transformed_image_cv = cv2.warpPerspective(
            reference_image_for_cv,
            M,
            output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # Convert back to 0-1 range if original was in that range
        if reference_image.max() <= 1.0:
            transformed_image = transformed_image_cv.astype(np.float32) / 255.0
        else:
            transformed_image = transformed_image_cv

        # Create transformation matrix for normalizing to [0,1]² space
        # For positions, we need to map to normalized space
        # Using flipped coordinates to match the image orientation
        norm_dst_pts = np.float32([[0, 0], [1, 0], [0, 1], [1, 1]])

        norm_M = cv2.getPerspectiveTransform(src_pts, norm_dst_pts)

        # Transform the positions
        # Scale the input positions if needed
        if positions is not None:
            scaled_positions = positions * ratio_ima_on_real

            # Add homogeneous coordinate
            homogeneous_positions = np.hstack(
                (scaled_positions, np.ones((len(scaled_positions), 1)))
            )

            # Apply transformation
            transformed = np.dot(norm_M, homogeneous_positions.T).T

            # Convert back from homogeneous coordinates
            normalized_positions = transformed[:, :2] / transformed[:, 2:3]
            valid_idx = ~np.isnan(normalized_positions[:, 0]) & ~np.isnan(
                normalized_positions[:, 1]
            )
            normalized_positions = normalized_positions[valid_idx]

        self.aligned_ref = transformed_image
        self.normalized_positions = (
            normalized_positions if normalized_positions is not None else None
        )

        return normalized_positions, transformed_image

    def _plot_coordinates_and_ref(
        self, normalized_positions=None, reference_image=None
    ):
        """
        Plots the transformed coordinates and reference image.
        Args:
            normalized_positions: Array of shape (n, 2) containing normalized positions
            reference_image: Numpy array of shape (320, 240) with values 0-1 representing the grayscale image

        """

        if normalized_positions is None:
            try:
                normalized_positions = self.normalized_positions
            except AttributeError:
                mask = ep.inEpochsMask(
                    self.positionTime, self.fullBehavior["Times"]["trainEpochs"]
                )[:, 0]
                normalized_positions = self.positions[mask]
        if reference_image is None:
            try:
                reference_image = self.aligned_ref
            except AttributeError:
                raise ValueError(
                    "No reference image found. Please provide a reference image."
                )

        AlignedXtsd = (
            normalized_positions[:, 0] if normalized_positions is not None else None
        )
        AlignedYtsd = (
            normalized_positions[:, 1] if normalized_positions is not None else None
        )

        # Define zones
        self.ZoneEpochAligned = self._compute_zone_epochs()

        fig, ax = plt.subplots()

        ax.imshow(
            reference_image,
            cmap="gray",
            extent=[0, 1, 0, 1],
            vmin=reference_image.min(),
            vmax=reference_image.max(),
            origin="lower",
        )

        if normalized_positions is not None:
            for z, zone in enumerate(self.ZoneDef):
                x_mask = (AlignedXtsd >= zone[0][0]) & (AlignedXtsd <= zone[0][1])
                y_mask = (AlignedYtsd >= zone[1][0]) & (AlignedYtsd <= zone[1][1])
                zone_mask = x_mask & y_mask
                ax.plot(
                    AlignedXtsd[zone_mask],
                    AlignedYtsd[zone_mask],
                    "--.",
                    color=self.zone_colors[zone],
                )

        ax.axhline(0, color="k")
        ax.axhline(1, color="k")
        ax.axvline(0, color="k")
        ax.axvline(1, color="k")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.legend(["SHK", "SF", "CNT", "SHKCNT", "SFCNT"])
        ax.axis("off")  # Hide axes
        ax.set_title(
            f"Transformed coordinates and reference image - {self.phase} session"
        )
        plt.tight_layout()
        plt.show()

        return fig

    def _compute_zone_epochs(self):
        """
        Computes the epochs for each zone based on the positions.
        """

        if not hasattr(self, "old_positions"):
            if hasattr(self, "positions"):
                AlignedXtsd = self.positions[:, 0]
                AlignedYtsd = self.positions[:, 1]
            else:
                AlignedXtsd = self.fullBehavior["Positions"][:, 0]
                AlignedYtsd = self.fullBehavior["Positions"][:, 1]
        else:
            AlignedXtsd = self.old_positions[:, 0]
            AlignedYtsd = self.old_positions[:, 1]

        times = self.positionTime.flatten()
        self.ZoneEpochAligned = dict()

        for zone_name, zone_lims in zip(self.ZoneLabels, self.ZoneDef):
            x_mask = (AlignedXtsd >= zone_lims[0][0]) & (AlignedXtsd <= zone_lims[0][1])
            y_mask = (AlignedYtsd >= zone_lims[1][0]) & (AlignedYtsd <= zone_lims[1][1])
            zone_mask = x_mask & y_mask
            self.ZoneEpochAligned[zone_name] = zone_mask
            setattr(self, f"{zone_name}_tsd", Tsd(t=times, d=zone_mask.astype(bool)))
            zone_interval = (
                getattr(self, f"{zone_name}_tsd").threshold(0.5, "above").time_support
            )
            setattr(self, f"{zone_name}_EpochAligned", zone_interval)

    def plot_maze_and_zones(self, savepath=None):
        """Plot maze boundaries and forbidden zones"""
        maze = np.array(MAZE_COORDS)
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        ax.plot(maze[:, 0], maze[:, 1], "k", alpha=0.5)

        for i, zone in enumerate(ZONEDEF):
            zone = np.array(zone)
            poly = Rectangle(
                (zone[0, 0], zone[1, 0]),
                width=zone[0, 1] - zone[0, 0],
                height=zone[1, 1] - zone[1, 0],
                alpha=0.8,
                color=ZONE_COLORS[ZONELABELS[i]],
                label=ZONELABELS[i],
                zorder=1,
            )
            ax.add_patch(poly)

        # add a red line that goes from the start to the end of the maze in the center of the arms, with regular points plotted
        linearized = np.array(
            [
                [0.17, 0],
                [0.17, 0.4],
                [0.17, 0.87],
                [0.5, 0.87],
                [0.83, 0.87],
                [0.83, 0.4],
                [0.83, 0],
            ]
        )
        ax.plot(
            linearized[:-1, 0],
            linearized[:-1, 1],
            "_-",
            color="r",
            alpha=1,
            linewidth=4,
            markersize=20,
            markeredgewidth=10,
            zorder=2,
        )
        ax.plot(
            linearized[-2:, 0],
            linearized[-2:, 1],
            "-",
            color="r",
            alpha=1,
            linewidth=4,
            markersize=20,
            markeredgewidth=10,
            zorder=2,
        )
        # make the last marker an arrow pointing downards
        ax.plot(
            linearized[-1, 0],
            linearized[-1, 1],
            "v",
            color="r",
            alpha=1,
            markersize=10,
            markeredgewidth=10,
            zorder=2,
        )

        # make the ticks bigger
        ax.tick_params(axis="both", which="major", labelsize=20)
        # make the legend bigger
        ax.legend(fontsize=20, loc="best", bbox_to_anchor=(0.3, 0.34), frameon=True)
        if savepath is not None:
            plt.savefig(savepath, dpi=300)
        plt.show()
        return fig

    def plot_linearized_maze(self, savepath=None):
        # now plot the maze all flattened, ie zone after the other on a flat line
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        old_start = (0, 0)
        for i, zone in enumerate(ZONEDEF):
            zone = np.array(zone)
            poly = Rectangle(
                old_start,
                width=0.2,
                height=0.35,
                alpha=0.6,
                color=ZONE_COLORS[ZONELABELS[i]],
                label=ZONELABELS[i],
                zorder=1,
            )
            old_start = (old_start[0] + 0.2, 0)
            ax.add_patch(poly)

        # plot the red line
        linearized = np.linspace(0, 1, 7)
        ax.plot(
            linearized[:-1],
            np.zeros_like(linearized[:-1]) + 0.17,
            "|-",
            color="r",
            alpha=1,
            label="Linearization",
            linewidth=4,
            markersize=20,
            markeredgewidth=10,
            zorder=2,
        )
        ax.plot(
            linearized[-2:],
            np.zeros_like(linearized[-2:]) + 0.17,
            "-",
            color="r",
            alpha=1,
            label="Linearization",
            linewidth=4,
            markersize=20,
            markeredgewidth=10,
            zorder=2,
        )
        ax.plot(
            linearized[-1],
            0.17,
            ">",
            color="r",
            alpha=1,
            markersize=10,
            markeredgewidth=10,
            zorder=1,
        )
        ax.tick_params(axis="both", which="major", labelsize=20)

        # make the y axis invisible
        ax.set_yticks([])
        # make the x ticks bigger
        ax.tick_params(axis="x", which="major", labelsize=20)
        ax.set_xlabel("Maze Linearized position", fontsize=20)
        ax.set_xlim(0, 1.1)
        ax.set_ylim(0, 0.35)
        if savepath is not None:
            plt.savefig(savepath, dpi=300)
        return fig

    def _get_traveling_direction(
        self,
        linearized_positions: np.ndarray,
        window_size: int = 4,
        method: str = "difference",
    ) -> np.ndarray:
        """
        Compute direction using rolling window approach based on the linearized position.

        Args:
            linearized_positions: 1D array of linearized positions
            window_size: Size of rolling window (default: 4)
            method: 'difference' or 'regression' (default: 'difference')

        Returns:
            Binary direction array (1 = forward, 0 = backward) of shape (n_points,).
        """
        if linearized_positions.ndim != 1:
            raise ValueError(
                f"Input must be a 1D array. Received shape: {linearized_positions.shape}"
            )

        n_points = len(linearized_positions)
        direction = np.zeros(n_points)

        if method == "difference":
            # Method 1: Compare start vs end of rolling window
            for i in range(n_points):
                # Define window bounds
                start_idx = max(0, i - window_size // 2)
                end_idx = min(n_points - 1, i + window_size // 2)

                if end_idx > start_idx:
                    # Compare average of first half vs second half of window
                    mid_point = (start_idx + end_idx) // 2
                    first_half = np.mean(
                        linearized_positions[start_idx : mid_point + 1]
                    )
                    second_half = np.mean(
                        linearized_positions[mid_point + 1 : end_idx + 1]
                    )
                    direction[i] = 1 if second_half > first_half else 0
                else:
                    # Fallback for edge cases
                    direction[i] = direction[i - 1] if i > 0 else 0

        elif method == "regression":
            # Method 2: Linear regression slope within window
            for i in range(n_points):
                start_idx = max(0, i - window_size // 2)
                end_idx = min(n_points, i + window_size // 2 + 1)

                if end_idx - start_idx >= 3:  # Need at least 3 points for regression
                    x = np.arange(start_idx, end_idx)
                    y = linearized_positions[start_idx:end_idx]

                    # Simple linear regression
                    slope = np.polyfit(x, y, 1)[0]
                    direction[i] = 1 if slope > 0 else 0
                else:
                    direction[i] = direction[i - 1] if i > 0 else 0

        return direction.astype(int)

    def _get_head_direction(self, positions, smoothing=True, return_as_deg=False):
        """
        Calculates heading direction based on X and Y coordinates. With one measurement we can only calculate heading direction

        Parameters
        ----------
        positions : (N, 2) array_like
            N samples of observations, containing X and Y coordinates
        smoothing : bool or int, optional
            If speeds should be smoothed, by default False/0
        return_as_deg : bool
            Return heading in radians or degree

        Returns
        -------
        heading_direction : (N, 1) array_like
            Heading direction of the animal
        """
        assert positions.shape[1] == 2, "positions must have 2 dimensions"
        X, Y = positions[:, 0], positions[:, 1]
        # Smooth diffs instead of speeds directly
        Xdiff = np.diff(X)
        Ydiff = np.diff(Y)
        if smoothing:
            Xdiff = smooth_signal(Xdiff, smoothing)
            Ydiff = smooth_signal(Ydiff, smoothing)
        # Calculate heading direction
        heading_direction = np.arctan2(Ydiff, Xdiff)
        heading_direction = np.append(heading_direction, heading_direction[-1])
        if return_as_deg:
            heading_direction = heading_direction * (180 / np.pi)

        return heading_direction

    def _get_speed(self, positions, interval, smoothing=True):
        """
        Calculate speed from X,Y coordinates

        Parameters
        ----------
        positions : (N, 2) array_like
            N samples of observations, containing X and Y coordinates
        interval : int
            Duration between observations (in s, equal to 1 / sr)
        smoothing : bool or int, optional
            If speeds should be smoothed, by default False/0

        Returns
        -------
        speed : (N, 1) array_like
            Instantenous speed of the animal
        """
        assert positions.shape[1] == 2, "positions must have 2 dimensions"
        X, Y = positions[:, 0], positions[:, 1]
        # Smooth diffs instead of speeds directly
        Xdiff = np.diff(X)
        Ydiff = np.diff(Y)
        if smoothing:
            Xdiff = smooth_signal(Xdiff, smoothing)
            Ydiff = smooth_signal(Ydiff, smoothing)
        speed = np.sqrt(Xdiff**2 + Ydiff**2) / interval
        speed = np.append(speed, speed[-1])

        return speed

    def get_training_imbalance(self, by_arm=True, positions=None):
        """
        Returns a simple ratio of left arm/shock zone vs right arm/safe zone training samples

        parameters
        ----------
        by_arm : bool, optional
            If True, returns the ratio of left arm to right arm training samples, else returns the ratio by zones. by default True

        positions : np.ndarray, optional

        returns
        -------
        ratio : float
            Ratio of left arm to right arm training samples or shock zone to safe zone training samples
        """
        if positions is None:
            training_mask = ep.inEpochsMask(
                self.fullBehavior["positionTime"],
                self.fullBehavior["Times"]["trainEpochs"],
            ).flatten()

            in_left_mask = (
                self.fullBehavior["Positions"][training_mask, 0] <= self.lower_x
            )
            in_right_mask = (
                self.fullBehavior["Positions"][training_mask, 0] >= self.upper_x
            )
            if not by_arm:
                in_left_mask = in_left_mask & (
                    self.fullBehavior["Positions"][training_mask, 1] <= self.zone_height
                )
                in_right_mask = in_right_mask & (
                    self.fullBehavior["Positions"][training_mask, 1] <= self.zone_height
                )
        else:
            in_left_mask = positions[:, 0] <= self.lower_x
            in_right_mask = positions[:, 0] >= self.upper_x
            if not by_arm:
                in_left_mask = in_left_mask & (positions[:, 1] <= self.zone_height)
                in_right_mask = in_right_mask & (positions[:, 1] <= self.zone_height)

        return np.sum(in_left_mask) / np.sum(in_right_mask)

    def get_freeze_epochs(
        self, th_immob_acc=1.7e7, smooth_fact_acc=30, min_drop_dur=2.0, merge_gap=0.3
    ):
        """
        Get freeze epochs based on smoothed accelero.

        Args:
            th_immob_acc (float): Threshold for immobility based on acceleration (default: 1.7e7).
            smooth_fact_acc (int): Smoothing factor for acceleration (default: 30).
            min_drop_dur (float): Minimum duration to drop short immobility epochs in seconds (default: 2.0).
            merge_gap (float): Maximum gap to merge close immobility epochs in seconds (default: 0.3).

        """
        import pandas as pd

        try:
            MovAccTsd = Tsd(
                t=self.fullBehavior["MovTimes"].flatten(),
                d=self.fullBehavior["MovAcc"].flatten(),
            )
        except (KeyError, AttributeError):
            try:
                freeze_epochs = self.fullBehavior["Times"]["FreezeEpoch"]
                warn(
                    "Movement acceleration data not found in fullBehavior. Returning FreezeEpoch from nnBehavior.mat."
                )
                return freeze_epochs
            except:
                warn(
                    "Nor Movement acceleration data nor nnBehavior.mat found. Returning empty FreezeEpoch."
                )
                return [[], []]

        # 2. Smoothing (Equivalent to runmean)
        # We use pandas rolling mean on the tsd data
        smoothed_data = (
            pd.Series(MovAccTsd.values)
            .rolling(window=smooth_fact_acc, center=True)
            .mean()
            .to_numpy()
        )
        NewMovAccTsd = Tsd(t=MovAccTsd.index, d=smoothed_data)

        self.mov_acc = NewMovAccTsd

        # 3. Thresholding (Direction 'Below')
        # threshold(val, "below") returns a Tsd; .time_support returns the Intervals
        FreezeAccEpoch = NewMovAccTsd.threshold(th_immob_acc, "below").time_support

        # 4. Cleaning the Intervals
        # merge_close_intervals -> merge_neighbors
        # drop_short_intervals -> drop_short_intervals
        FreezeAccEpoch = FreezeAccEpoch.merge_close_intervals(merge_gap)
        FreezeAccEpoch = FreezeAccEpoch.drop_short_intervals(min_drop_dur)
        self.freeze_epochs = FreezeAccEpoch

        return self.freeze_epochs

    def get_slow_breathing_freeze_epochs(self, thresh=4.5, network_path=None, **kwargs):
        freeze_epochs = self.get_freeze_epochs()
        if freeze_epochs is None:
            warnings.warn(
                f"Freeze epochs could not be computed. Please check the freeze detection parameters for {os.path.basename(os.path.dirname(self.baseName))}"
            )
            return None

        respi_spectro = self.get_respi_data(network_path=network_path)
        breathing_rate, power = self.compute_breathing_rate(
            spectro_tsd=respi_spectro, **kwargs
        )

        under_thresh = breathing_rate.threshold(thresh, "below").time_support

        self.slow_freeze_epochs = freeze_epochs.intersect(under_thresh)

        return self.slow_freeze_epochs

    def get_fast_breathing_freeze_epochs(self, thresh=4.5, network_path=None, **kwargs):
        freeze_epochs = self.get_freeze_epochs()
        if freeze_epochs is None:
            warnings.warn(
                f"Freeze epochs could not be computed. Please check the freeze detection parameters for {os.path.basename(os.path.dirname(self.baseName))}"
            )
            return None

        respi_spectro = self.get_respi_data(network_path=network_path)
        breathing_rate, power = self.compute_breathing_rate(
            spectro_tsd=respi_spectro, **kwargs
        )

        above_thresh = breathing_rate.threshold(thresh, "above").time_support

        self.fast_freeze_epochs = freeze_epochs.intersect(above_thresh)

        return self.fast_freeze_epochs

    def get_ripples_epochs(self, before=0.0, after=0.15):
        self.tRipples = self.fullBehavior["Times"].get("tRipples", None)
        if self.tRipples is None:
            warnings.warn(
                f"tRipples is not available in fullBehavior['Times']. Please provide tRipples to compute ripple epochs for {os.path.basename(os.path.dirname(self.baseName))}"
            )
            return None

        self.tRipples = self.tRipples.flatten()
        ripples_epochs = (
            IntervalSet(np.array([[t - before, t + after] for t in self.tRipples]))
            .drop_short_intervals(0.015)
            .merge_close_intervals(0.005)
        )
        self.ripples_epochs = ripples_epochs
        return self.ripples_epochs

    def get_stim_epochs(self, before=0.0, after=0.02):
        start_stim = self.fullBehavior["Times"].get("start_stim", None)
        stop_stim = self.fullBehavior["Times"].get("stop_stim", None)
        if start_stim is None and stop_stim is None:
            warnings.warn(
                f"Both startStim and stopStim are absent. Please provide at least one of them for {os.path.basename(os.path.dirname(self.baseName))}"
            )
        else:
            start_stim = (
                np.array(start_stim).flatten() if start_stim is not None else None
            )
            stop_stim = np.array(stop_stim).flatten() if stop_stim is not None else None
            self.stim_epochs = IntervalSet(
                np.array(
                    [
                        [t_bef - before, t_aft + after]
                        for t_bef, t_aft in zip(start_stim, stop_stim)
                    ]
                )
            )
            return self.stim_epochs

    def get_mov_epochs(self):

        t = self.fullBehavior["positionTime"].flatten()
        d = self.fullBehavior["Speed"].flatten()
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
        self.mov_epochs = (
            smoothed_speed.threshold(3, "aboveequal")
            .time_support.merge_close_intervals(0.2)
            .drop_short_intervals(1)
        )

        return self.mov_epochs

    def add_sleep_scoring(
        self,
        force: bool = False,
        folder: Optional[str] = None,
        network_path: Optional[str] = None,
    ):
        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        cache_key = ("sleep_scoring", os.path.abspath(folder or self.folder))
        if cache_key in self._lazy_cache and not force:
            sleep_scoring = self._lazy_cache[cache_key]
        else:
            if network_path is None:
                warnings.warn(
                    "Network path must be provided if sleep scoring is not found in the local folder."
                )
            sleep_scoring = LazySleepScoring(
                folder_path=folder if folder else self.folder,
                fallback_network_path=network_path,
            )

            self._lazy_cache[cache_key] = sleep_scoring
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        self.sleep_scoring = sleep_scoring
        return self.sleep_scoring

    def get_sws_epochs(
        self, force: bool = False, folder: Optional[str] = None, network_path=None
    ):
        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        cache_key = ("sleep_scoring", os.path.abspath(folder or self.folder))
        if cache_key in self._lazy_cache and not force:
            sleep_scoring = self._lazy_cache[cache_key]
        else:
            from neuroencoders.utils.wrappers import loadSleepScoring

            try:
                sleep_scoring = loadSleepScoring(
                    self.folder if folder is None else folder
                )
            except FileNotFoundError:
                if network_path is not None:
                    sleep_scoring = loadSleepScoring(network_path)
                else:
                    raise FileNotFoundError(
                        f"Sleep scoring file not found in {folder or self.folder} and no network path provided."
                    )
            self._lazy_cache[cache_key] = sleep_scoring
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if "sws_epochs" in sleep_scoring:
            self.sws_epochs = sleep_scoring["sws_epochs"]
            return self.sws_epochs

        raise KeyError("SleepScoring cache does not contain 'sws_epochs'.")

    def get_rem_epochs(
        self, force: bool = False, folder: Optional[str] = None, network_path=None
    ):
        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        cache_key = ("sleep_scoring", os.path.abspath(folder or self.folder))
        if cache_key in self._lazy_cache and not force:
            sleep_scoring = self._lazy_cache[cache_key]
        else:
            from neuroencoders.utils.wrappers import loadSleepScoring

            try:
                sleep_scoring = loadSleepScoring(
                    self.folder if folder is None else folder
                )
            except FileNotFoundError:
                if network_path is not None:
                    sleep_scoring = loadSleepScoring(network_path)
                else:
                    raise FileNotFoundError(
                        f"Sleep scoring file not found in {folder or self.folder} and no network path provided."
                    )
            self._lazy_cache[cache_key] = sleep_scoring
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if "rem_epochs" in sleep_scoring:
            self.rem_epochs = sleep_scoring["rem_epochs"]
            return self.rem_epochs

        raise KeyError("SleepScoring cache does not contain 'rem_epochs'.")

    def get_sleep_wake_epochs(
        self, force: bool = False, folder: Optional[str] = None, network_path=None
    ):
        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        cache_key = ("sleep_scoring", os.path.abspath(folder or self.folder))
        if cache_key in self._lazy_cache and not force:
            sleep_scoring = self._lazy_cache[cache_key]
        else:
            from neuroencoders.utils.wrappers import loadSleepScoring

            try:
                sleep_scoring = loadSleepScoring(
                    self.folder if folder is None else folder
                )
            except FileNotFoundError:
                if network_path is not None:
                    sleep_scoring = loadSleepScoring(network_path)
                else:
                    raise FileNotFoundError(
                        f"Sleep scoring file not found in {folder or self.folder} and no network path provided."
                    )
            self._lazy_cache[cache_key] = sleep_scoring
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if "wake_epochs" in sleep_scoring:
            self.wake_epochs_in_sleep = sleep_scoring["wake_epochs"]
            return self.wake_epochs_in_sleep

        raise KeyError("SleepScoring cache does not contain 'wake_epochs'.")

    def get_micro_wake_epochs(
        self, force: bool = False, folder: Optional[str] = None, network_path=None
    ):
        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        cache_key = ("sleep_scoring", os.path.abspath(folder or self.folder))
        if cache_key in self._lazy_cache and not force:
            sleep_scoring = self._lazy_cache[cache_key]
        else:
            from neuroencoders.utils.wrappers import loadSleepScoring

            try:
                sleep_scoring = loadSleepScoring(
                    self.folder if folder is None else folder
                )
            except FileNotFoundError:
                if network_path is not None:
                    sleep_scoring = loadSleepScoring(network_path)
                else:
                    raise FileNotFoundError(
                        f"Sleep scoring file not found in {folder or self.folder} and no network path provided."
                    )
            self._lazy_cache[cache_key] = sleep_scoring
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if "microwake_epochs" in sleep_scoring:
            self.microwake_epochs = sleep_scoring["microwake_epochs"]
            return self.microwake_epochs

        raise KeyError("SleepScoring cache does not contain 'microwake_epochs'.")

    def get_spindle_epochs(
        self, force: bool = False, folder: Optional[str] = None, network_path=None
    ):
        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        cache_key = ("spindles_scoring", os.path.abspath(folder or self.folder))
        if cache_key in self._lazy_cache and not force:
            sleep_scoring = self._lazy_cache[cache_key]
        else:
            from neuroencoders.utils.wrappers import loadSpindlesScoring

            try:
                sleep_scoring = loadSpindlesScoring(
                    self.folder if folder is None else folder
                )
            except FileNotFoundError:
                if network_path is not None:
                    sleep_scoring = loadSpindlesScoring(network_path)
                else:
                    raise FileNotFoundError(
                        f"Spindles scoring file not found in {folder or self.folder} and no network path provided."
                    )
            self._lazy_cache[cache_key] = sleep_scoring
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if "spindle_epochs" in sleep_scoring:
            self.spindle_epochs = sleep_scoring["spindle_epochs"]
            return self.spindle_epochs

        if "SpindlesEpoch_PFCx_epochs" in sleep_scoring:
            self.spindle_epochs = sleep_scoring["SpindlesEpoch_PFCx_epochs"]
            return self.spindle_epochs

        raise KeyError(
            f"Spindle Scoring cache does not contain 'spindle_epochs'. Found keys: {list(sleep_scoring.keys())}."
        )

    def get_delta_epochs(
        self, force: bool = False, folder: Optional[str] = None, network_path=None
    ):
        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        cache_key = ("delta_scoring", os.path.abspath(folder or self.folder))
        if cache_key in self._lazy_cache and not force:
            delta_scoring = self._lazy_cache[cache_key]
        else:
            from neuroencoders.utils.wrappers import loadDeltaScoring

            try:
                delta_scoring = loadDeltaScoring(
                    self.folder if folder is None else folder
                )
            except FileNotFoundError:
                if network_path is not None:
                    delta_scoring = loadDeltaScoring(network_path)
                else:
                    raise FileNotFoundError(
                        f"Sleep scoring file not found in {folder or self.folder} and no network path provided."
                    )
            self._lazy_cache[cache_key] = delta_scoring
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if "deltas_PFCx_epochs" in delta_scoring:
            self.delta_epochs = delta_scoring["deltas_PFCx_epochs"]
            return self.delta_epochs

        if "delta_epochs" in delta_scoring:
            self.delta_epochs = delta_scoring["delta_epochs"]
            return self.delta_epochs

        if "alldeltas_PFCx_epochs" in delta_scoring:
            self.delta_epochs = delta_scoring["alldeltas_PFCx_epochs"]
            return self.delta_epochs

        raise KeyError(
            f"Delta Scoring cache does not contain 'delta_epochs'. Found keys: {list(delta_scoring.keys())}"
        )

    def get_spike_data(self, folder=None, add_to_attr=True, force=False) -> TsGroup:
        """
        Get spike data from the DataHelper and store it in the fullBehavior dict for later use.
        """
        from neuroencoders.utils.wrappers import loadSpikeData

        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        if folder is None:
            folder = self.folder
        folder = os.path.abspath(folder)
        cache_key = ("spikeData", folder)

        if cache_key in self._lazy_cache and not force:
            spike_group = self._lazy_cache[cache_key]
        else:
            if (
                hasattr(self, "spikeData")
                and isinstance(self.spikeData, TsGroup)
                and not force
            ):
                return self.spikeData

            spikes, shanks, spikedata = loadSpikeData(folder)
            spike_group = TsGroup(spikes)
            self._lazy_cache[cache_key] = spike_group
            self._lazy_cache["shanks"] = shanks
            if len(self._lazy_cache) > 8:
                self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if add_to_attr:
            self.spikeData = spike_group
            self.shank_info = self._lazy_cache["shanks"]

        return spike_group

    def get_lfp_data(
        self,
        folder=None,
        channel_type=None,
        network_path=None,
        add_to_attr=True,
        force=False,
    ) -> Dict:
        """
        Get LFP data from the DataHelper and store it as a dict for every relevant channel in ChannelsToAnalyse.
        """
        from neuroencoders.utils.wrappers import loadLFPData

        alias_dict = {
            "ripple": "dHPC_rip",
            "ripples": "dHPC_rip",
            "theta": "ThetaREM",
            "respi": "Bulb_deep",
            "delta": "PFCx_deltadeep",
            "hpc": ["dHPC_rip", "dHPC_sup", "dHPC_deep", "nonrip"],
            "pfc": [
                "PFCx_deltadeep",
                "PFCx_deltasup",
                "PFCx_deep",
                "PFCx_sup",
                "PFCx_spindle",
            ],
        }

        if (
            hasattr(self, "lfpData")
            and hasattr(self, "lfpChannels")
            and isinstance(self.lfpData, dict)
            and not force
        ):
            lfp_data = self.lfpData
            channels = self.lfpChannels
        else:
            if folder is None:
                folder = self.folder

            try:
                lfp_data, channels = loadLFPData(folder, lazy=True)
            except FileNotFoundError:
                if network_path is not None:
                    lfp_data, channels = loadLFPData(network_path, lazy=True)
                else:
                    raise FileNotFoundError(
                        f"LFP data not found in {folder}. Please check the path and try again."
                    )
            if add_to_attr:
                self.lfpData = lfp_data
                self.lfpChannels = channels

        if channel_type is not None:
            channel_type = alias_dict.get(channel_type.lower(), channel_type.lower())
            if not isinstance(channel_type, list):
                channel_type = [channel_type]

            filtered_lfp_data = {}
            for ch in channel_type:
                matches = [lfp_data[k] for k in lfp_data if ch.lower() in k.lower()]
                if matches:
                    filtered_lfp_data[ch] = matches[0] if len(matches) == 1 else matches

            if len(list(filtered_lfp_data.keys())) == 1:
                return filtered_lfp_data[list(filtered_lfp_data.keys())[0]]
            return filtered_lfp_data if filtered_lfp_data else lfp_data

        return lfp_data

    def get_neuron_classifications(
        self,
        folder: Optional[str] = None,
        add_to_attr: bool = True,
        force: bool = False,
    ):
        """
        Get neuron classifications from the DataHelper and store it in the fullBehavior dict for later use.
        """
        from neuroencoders.utils.wrappers import loadNeuronClassifications

        if hasattr(self, "neuronClassifications") and not force:
            return self.neuronClassifications

        if folder is None:
            folder = self.folder

        basic_neuron_info, neuron_classifications = loadNeuronClassifications(folder)
        if add_to_attr:
            self.neuronClassifications = np.array(neuron_classifications)
            self.basicNeuronInfo = basic_neuron_info

        return np.array(neuron_classifications)

    @staticmethod
    def _as_memmap_if_large(array: np.ndarray, threshold_bytes: int = 64 * 1024 * 1024):
        """Persist large arrays to a temporary np.memmap to keep RAM usage bounded."""
        if not isinstance(array, np.ndarray):
            return array

        if array.size == 0:
            return array

        if array.nbytes <= threshold_bytes:
            return array

        fd, temp_path = tempfile.mkstemp(prefix="respi_", suffix=".npy")
        os.close(fd)

        # Write initial array data to disk using standard open_memmap
        mm = np.lib.format.open_memmap(
            temp_path, mode="w+", dtype=array.dtype, shape=array.shape
        )
        mm[...] = array
        mm.flush()  # Ensure data is flushed to disk

        return PicklableMemmap(
            filename=temp_path, dtype=array.dtype, shape=array.shape, mode="r+"
        )

    def get_respi_data(
        self,
        folder: Optional[str] = None,
        add_to_attr=True,
        force=False,
        network_path: Optional[str] = None,
    ) -> Tsd:
        """Get respiratory spectro from the DataHelper and store it in the fullBehavior dict for later use."""
        from neuroencoders.utils.wrappers import loadRespiData

        if not hasattr(self, "_lazy_cache"):
            self._lazy_cache = {}

        if folder is None:
            folder = self.folder
        folder = os.path.abspath(folder)

        cache_key = ("respiData", folder, network_path)

        if cache_key in self._lazy_cache and not force:
            return self._lazy_cache[cache_key]

        if hasattr(self, "respiData") and isinstance(self.respiData, Tsd) and not force:
            print("Respiratory data already loaded, returning existing data.")
            return self.respiData

        # Define location hierarchy and target filenames
        locations = [loc for loc in [folder, network_path] if loc is not None]
        filenames = ["B*_Low_Spectrum.mat", "Bulb_deep*_Low_Spectrum.mat"]

        target_file = None

        # 1. Search for an existing spectrum file in order of preference
        for loc in locations:
            for name in filenames:
                matches = glob.glob(os.path.join(loc, name))
                if matches:
                    target_file = sorted(matches)[0]
                    break
            if target_file:
                break

        # 2. Fallback: check if MATLAB reconstruction can be triggered in candidate folders
        if target_file is None:
            for loc in locations:
                if os.path.isdir(os.path.join(loc, "LFPData")) and os.path.isdir(
                    os.path.join(loc, "ChannelsToAnalyse")
                ):
                    target_file = os.path.join(loc, filenames[0])
                    break

        if target_file is None:
            target_file = os.path.join(locations[0], filenames[0])

        # 3. Load and parse respiration data
        respi_values, respi_times, freqs = loadRespiData(target_file)

        freqs = np.round(freqs, 2)
        respi_values = np.asarray(respi_values)
        if respi_values.size > 0:
            respi_values = self._as_memmap_if_large(respi_values)

        respi_tsd = TsdFrame(respi_times, respi_values, columns=freqs)

        self._lazy_cache[cache_key] = respi_tsd
        if len(self._lazy_cache) > 8:
            self._lazy_cache.pop(next(iter(self._lazy_cache)))

        if add_to_attr:
            self.respiData = respi_tsd

        return respi_tsd

    def compute_breathing_rate(
        self,
        f: Optional[List] = None,
        t: Optional[List] = None,
        data_spectro: Optional[np.ndarray] = None,
        spectro_tsd: Optional[TsdFrame] = None,
        **kwargs,
    ) -> Tuple[Tsd, Tsd]:
        """
        Convert spectrogram data into dominant frequencies and power over time.

        Parameters:
        -----------
        Either
        f : array-like
            Frequency axis vector.
        t : array-like
            Time axis vector (e.g., in 1e-4s).
        data_spectro : 2D array-like
            Spectrogram data matrix of shape (time_bins, frequency_bins).

        Or
        spectro_tsd : TsdFrame that already contains the spectrogram data with time index and frequency columns.

        **kwargs:
            bin_size (int): Size of the binning window. Default is 1.
            frequency_band (list/tuple): [min_freq, max_freq]. Default is [2, 8].
            smooth_fact (int): Window size for smoothing the frequency output.

        Returns:
        --------
        spectrum_frequency : pynapple.Tsd
            Time series of the dominant frequencies.
        power_tsd : pynapple.Tsd
            Time series of the power at those peak frequencies.
        """
        if f is None and t is None and data_spectro is None and spectro_tsd is None:
            raise ValueError(
                "Either (f, t, data_spectro) or spectro_tsd must be provided."
            )

        # 1. Handle optional arguments (varargin equivalent)
        bin_size = kwargs.get("bin_size", 1)
        frequency_band = kwargs.get("frequency_band", [2, 8])
        smooth_fact = kwargs.get("smooth_fact", 2)

        print(
            f"Using bin_size={bin_size}, frequency_band={frequency_band}, smooth_fact={smooth_fact}"
        )

        if spectro_tsd is not None:
            if not isinstance(spectro_tsd, TsdFrame):
                raise ValueError("spectro_tsd must be a TsdFrame.")
            t = spectro_tsd.times()
            f = spectro_tsd.columns.astype(float).values
            data_spectro = spectro_tsd.values

        f = np.asarray(f)
        t = np.asarray(t)
        data_spectro = np.asarray(data_spectro)

        # 2. Find closest indices for the frequency band
        f_diff_median = np.median(np.diff(f))

        # MATLAB: find(f > band - median & f < band + median)
        f1_indices = np.where(
            (f > frequency_band[0] - f_diff_median)
            & (f < frequency_band[0] + f_diff_median)
        )[0]
        f2_indices = np.where(
            (f > frequency_band[1] - f_diff_median)
            & (f < frequency_band[1] + f_diff_median)
        )[0]

        if len(f1_indices) == 0 or len(f2_indices) == 0:
            raise ValueError(
                "Frequency band bounds could not be matched with the frequency vector."
            )

        f1 = np.min(f1_indices)
        f2 = np.min(f2_indices)

        # 3. Extract peak power and peak frequency indices
        if bin_size == 1:
            # Slice data for the frequency band
            spectro_slice = data_spectro[
                :, f1 : f2 + 1
            ]  # +1 to include f2 in Python slicing

            # Max along the frequency axis (axis=1)
            power = np.max(spectro_slice, axis=1)
            spectrum_peak = np.argmax(spectro_slice, axis=1)
            time_vector = t
        else:
            num_bins = int(np.ceil(len(t) / bin_size)) - 1
            power = np.zeros(num_bins)
            spectrum_peak = np.zeros(num_bins, dtype=int)
            time_vector = np.zeros(num_bins)

            for i in range(num_bins):
                # MATLAB: (i-1)*bin_size+1:i*bin_size -> Python slicing: i*bin_size : (i+1)*bin_size
                start_idx = i * bin_size
                end_idx = (i + 1) * bin_size

                # Equivalent to MATLAB nanmean(Data_Spectro(..., F1:F2))
                mean_spectro_window = np.nanmean(
                    data_spectro[start_idx:end_idx, f1 : f2 + 1], axis=0
                )

                power[i] = np.max(mean_spectro_window)
                spectrum_peak[i] = np.argmax(mean_spectro_window)

                # Mean time for the bin
                time_vector[i] = np.nanmean([t[start_idx], t[end_idx - 1]])

        # 4. Map indices back to actual frequencies and handle noise/boundaries
        frequencies_with_noise = f[spectrum_peak + f1]

        # Set values exactly equal to the lower bound frequency to NaN
        frequencies_with_noise = np.where(
            frequencies_with_noise == f[f1], np.nan, frequencies_with_noise
        )

        # 5. Apply Smoothing (Equivalent to runmean_BM)
        if smooth_fact is not None and smooth_fact > 1:
            # Using pandas rolling mean to mimic running mean with NaN handling
            frequencies_with_noise = (
                pd.Series(frequencies_with_noise)
                .rolling(window=smooth_fact, center=True, min_periods=1)
                .mean()
                .to_numpy()
            )

        # 6. Assign NaNs to power where frequency is NaN
        power = np.where(np.isnan(frequencies_with_noise), np.nan, power)

        # 7. Convert to pynapple Time Series Data (tsd) objects
        spectrum_frequency = Tsd(t=time_vector, d=frequencies_with_noise)
        power_tsd = Tsd(t=time_vector, d=power)

        return spectrum_frequency, power_tsd

    def compute_firing_rate(
        self, spike_group: Optional[TsGroup] = None, bin_size=0.01
    ) -> TsdFrame:
        """
        Compute firing rate from spike data using a Gaussian kernel.

        Args:
            spike_group: A TsGroup containing spike times. If None, uses self.spikeData.
            bin_size: Size of the bins for counting spikes (in seconds).
        """

        if spike_group is None:
            if not hasattr(self, "spikeData"):
                warn("loading spike data from scratch")
                self.spikeData = self.get_spike_data()
            spike_group = self.spikeData

        firing_rates = spike_group.count(bin_size) / bin_size
        firing_rates_smoothed = gaussian_filter1d(firing_rates, sigma=1)

        return firing_rates_smoothed

    def get_zone_occupancy(
        self,
        session_type="TestPre",
        num_sess: Optional[int] = None,
        zone: str = "Shock",
    ):
        """Calculates the ratio of time spent in a specific zone during a given

        behavioral session epoch (matching the original CalculateZoneOccupancy logic).

        Parameters
        ----------
        session_type : str
            The target session identifier, e.g., 'TestPre' or 'TestPost'
        zone_idx : int
            The index of the zone. Currently, zone_idx=0 represents the Shock Zone.

        Returns
        -------
        occupancy_ratio : float
            The ratio of total frames/time spent in the zone relative to the session.
        """

        # 1. Dynamically locate the targeted session interval from sessionNames
        session_names = self.fullBehavior["Times"].get("sessionNames", [])
        starts = self.fullBehavior["Times"].get("sessionStart", [])
        stops = self.fullBehavior["Times"].get("sessionStop", [])

        # Find matching session index
        session_id = []
        for idx, name in enumerate(session_names):
            if "sleep" in name.lower():
                continue
            if (
                session_type.lower() in name.lower()
                or name.lower() in session_type.lower()
            ):
                if num_sess is None or len(session_id) < num_sess:
                    session_id.append(idx)

        if not session_id:
            # Fallback tracking indicator if name matching fails
            raise KeyError(
                f"Session type '{session_type}' not found in recording metadata."
            )

        # 2. Restrict global spatial tracking vectors to our explicit session time window
        session_interval = IntervalSet(start=starts[session_id], end=stops[session_id])

        # Reconstruct positions frame tracking array
        pos_tsd = TsdFrame(
            t=self.fullBehavior["positionTime"].flatten(),
            d=self.fullBehavior["Positions"],
        ).restrict(session_interval)

        if len(pos_tsd) == 0:
            return 0.0

        # 3. Apply exact spatial limits from ZONEDEF
        # ZONEDEF structure: [[x_min, x_max], [y_min, y_max]]
        zone_idx = ZONELABELS.index(zone)
        x_lim, y_lim = ZONEDEF[zone_idx]

        in_zone_mask = (
            (pos_tsd.values[:, 0] >= x_lim[0])
            & (pos_tsd.values[:, 0] <= x_lim[1])
            & (pos_tsd.values[:, 1] >= y_lim[0])
            & (pos_tsd.values[:, 1] <= y_lim[1])
        )

        return np.sum(in_zone_mask) / len(pos_tsd)

    def get_first_entry_latency(
        self,
        session_type="TestPre",
        num_sess: Optional[int] = None,
        zone: str = "Shock",
        max_duration=None,
    ):
        """Calculates the entry latency (in seconds) using exact ZONEDEF bounds."""
        # 1. Match session name tracking intervals
        session_names = self.fullBehavior["Times"].get("sessionNames", [])
        starts = self.fullBehavior["Times"].get("sessionStart", [])
        stops = self.fullBehavior["Times"].get("sessionStop", [])

        # Find matching session index
        session_id = []
        for idx, name in enumerate(session_names):
            if "sleep" in name.lower():
                continue
            if (
                session_type.lower() in name.lower()
                or name.lower() in session_type.lower()
            ):
                if num_sess is None or len(session_id) < num_sess:
                    session_id.append(idx)

        if not session_id:
            # Fallback tracking indicator if name matching fails
            raise KeyError(
                f"Session type '{session_type}' not found in recording metadata."
            )

        # 2. Slice specific spatial tracking frame epochs
        session_interval = IntervalSet(start=starts[session_id], end=stops[session_id])
        pos_tsd = TsdFrame(
            t=self.fullBehavior["positionTime"].flatten(),
            d=self.fullBehavior["Positions"],
        ).restrict(session_interval)

        if len(pos_tsd) == 0:
            if max_duration is not None:
                return float(max_duration)
            return None

        # 3. Apply boundary check using ZONEDEF limits
        zone_idx = ZONELABELS.index(zone)
        x_lim, y_lim = ZONEDEF[zone_idx]

        in_zone_mask = (
            (pos_tsd.values[:, 0] >= x_lim[0])
            & (pos_tsd.values[:, 0] <= x_lim[1])
            & (pos_tsd.values[:, 1] >= y_lim[0])
            & (pos_tsd.values[:, 1] <= y_lim[1])
        )
        in_zone_intervalset = (
            Tsd(t=pos_tsd.times(), d=in_zone_mask.astype(int))
            .threshold(0.5, "above")
            .time_support
        )
        # drop short intervals that are less than 1 seconds
        in_zone_intervalset = in_zone_intervalset.drop_short_intervals(1.5)

        if in_zone_intervalset.tot_length() <= 1:
            if max_duration is not None:
                return float(max_duration)
            return None

        # Latency calculation based on tracking timeline
        first_entry_time = in_zone_intervalset.as_units("s").start[0]
        session_start_time = pos_tsd.start_time()
        latency = first_entry_time - session_start_time

        if max_duration is not None:
            return float(np.minimum(latency, max_duration))
        return float(latency)

    def get_config(self):
        """
        Returns a dict containing the parameters of the DataHelper, useful for serialization and logging.
        """
        config = {
            "mode": self.mode,
            "target": self.target,
            "force_ref": self.force_ref,
            "isPredLoss": self.isPredLoss,
            "phase": self.phase,
            "windowSize": self.windowSize,
            "nGroups": self.nGroups,
            "folder": self.folder,
        }
        return config

    @classmethod
    def from_config(cls, config):
        """
        Update the parameters of the DataHelper from a config dict, useful for deserialization and logging.
        """
        return cls(**config)


class Params:
    """
    Class to store the parameters of the project.

        helper: instance of the DataHelper class
        windowSize: size of the window in seconds (see neuroencoder for arg default)
        nEpochs: number of epochs to train the network
    """

    _skip_new = False

    def __new__(cls, *args, load_path=None, **kwargs):
        if cls._skip_new:
            # Bypass __new__ if already called during loading from pickle
            return super().__new__(cls)
        # Extract required parameters
        if len(args) >= 1:
            helper = args[0]
            args = args[1:]
        else:
            helper = kwargs.pop("helper", None)

        if len(args) >= 1:
            windowSize = args[0]
            args = args[1:]
        else:
            windowSize = kwargs.pop("windowSize", None)

        if helper is None:
            return super().__new__(cls)

        # By default, we try to load Params from pickle if available
        if kwargs.pop("load_at_init", True):
            if load_path is not None:
                params_path = load_path
            else:
                params_path = os.path.abspath(
                    os.path.join(
                        helper.folderResult,
                        str(int(windowSize * 1000)),
                        "Parameters.pkl",
                    )
                )
                print(f"Looking for existing Params at: {params_path}")
            if os.path.isfile(params_path):
                # load the params from pickle using the load classmethod
                loaded = cls.load(params_path)
                if isinstance(loaded, cls) and "_loaded_from_pickle" in dir(loaded):
                    print("Loading existing Params from pickle file...")
                    loaded._copy_from_helper(helper)
                    # WARNING: re initialize for method vs attribute, idk why this was done this way in the first place
                    loaded.nGroups_groups = (
                        helper.nGroups() if callable(helper.nGroups) else helper.nGroups
                    )
                    loaded.dimOutput = (
                        helper.dim_output()
                        if callable(helper.dim_output)
                        else helper.dim_output
                    )  # dimension of what needs to be predicted
                    loaded.originalDimOutput = (
                        helper.old_positions.shape[1]
                        if hasattr(helper, "old_positions")
                        else helper.dim_output()
                    )  # original dimension
                    loaded.nChannelsPerGroup = (
                        helper.numChannelsPerGroup()
                        if callable(helper.numChannelsPerGroup)
                        else helper.numChannelsPerGroup
                    )  # number of channels per "spiking" anatomical group
                    for k, v in kwargs.items():
                        setattr(loaded, k, v)

                    if hasattr(loaded, "windowSizeMS") and not hasattr(
                        loaded, "windowSize"
                    ):
                        loaded.windowSize = loaded.windowSize / 1000
                        if "windowSize" not in kwargs:
                            kwargs["windowSize"] = loaded.windowSize
                    return loaded  # Return the loaded instance
        else:
            print("Not loading Params from pickle as per user request.")

        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        """
        Initialize the Params object with required and optional parameters.

        Args:
            *args: positional arguments, expected to contain:
                - helper (DataHelper instance)
                - windowSize (float, in seconds)
            **kwargs: optional keyword arguments, can include:
                - nEpochs (int, default 100)
                - phase (str, optional)
                - batch_size (int, default 256)
                - save_json (bool, default False)
                - isTransformer (bool, optional, default True)
                - transform_w_log (bool, optional, default False)
        """
        if getattr(self, "_loaded_from_pickle", False):
            # Already loaded from pickle, skip initialization
            return

        # Extract required parameters
        if len(args) >= 1:
            helper = args[0]
            args = args[1:]
        else:
            helper = kwargs.pop("helper", None)

        if len(args) >= 1:
            windowSize = args[0]
            args = args[1:]
        else:
            windowSize = kwargs.pop("windowSize", None)

        if helper is None:
            raise ValueError("helper (DataHelper instance) is required")
        if windowSize is None:
            raise ValueError("windowSize is required")

        # Extract optional parameters
        nEpochs = kwargs.pop("nEpochs", 100)
        phase = kwargs.pop("phase", None)
        batch_size = kwargs.pop("batch_size", 256)
        save_json = kwargs.pop("save_json", False)

        # Initialize attributes
        self.date = date.today().strftime("%Y-%m-%d")

        # Store parameters
        self.nEpochs = nEpochs
        self.phase = phase
        self.batch_size = batch_size
        self.batchSize = batch_size
        if not hasattr(self, "windowSize"):
            self.windowSize = windowSize  # in seconds
            self.windowSizeMS = int(windowSize * 1000)  # in milliseconds

        self.earlyStop_start = kwargs.pop("earlyStop_start", 30)
        # add the helper object
        self.helper = helper
        # Initialize all other parameters...
        self._initialize_params_attributes(helper, **kwargs)
        # save those to json file
        if save_json and not os.path.isfile(
            os.path.abspath(os.path.join(self.resultsPath, "params.json"))
        ):
            self.save_params_to_json()
        if not os.path.isfile(os.path.join(self.resultsPath, "Parameters.pkl")):
            # save the parameters to a pickle file
            save_project_to_pickle(
                self, output=os.path.join(self.resultsPath, "Parameters.pkl")
            )
        self._copy_from_helper(helper)
        # re initialize for method vs attribute
        self._initialize_params_attributes(helper, **kwargs)

    def _initialize_params_attributes(self, helper, **kwargs):
        """
        Initialize all parameters from the helper object and set default values.
        This is where you want to modify or add any additional parameters.
        """
        self.all_args = kwargs.get("all_args", None)
        self.mixed_loss = kwargs.get("mixed_loss", False)
        self.git_info = get_git_info()
        try:
            self.nGroups = helper.nGroups()  # number of anatomical spiking groups
        except:
            self.nGroups = helper.nGroups
        try:
            self.dimOutput = (
                helper.dim_output()
            )  # dimension of what needs to be predicted
        except:
            self.dimOutput = helper.dim_output

        try:
            self.originalDimOutput = (
                helper.old_positions.shape[1]
                if hasattr(helper, "old_positions")
                else helper.dim_output()
            )  # original dimension
        except:
            self.originalDimOutput = (
                helper.old_positions.shape[1]
                if hasattr(helper, "old_positions")
                else helper.dim_output
            )

        try:
            self.nChannelsPerGroup = (
                helper.numChannelsPerGroup()
            )  # number of channels per "spiking" anatomical group
        except:
            self.nChannelsPerGroup = helper.numChannelsPerGroup
        self.length = 0
        self.target = (
            helper.target
        )  # target to predict, e.g. "pos", "lin", "direction", etc.
        self.resultsPath = os.path.join(
            helper.folderResult,
            str(int(self.windowSizeMS)),
        )  # path to save results

        # regarding data augmentation
        self.dataAugmentation = kwargs.pop("dataAugmentation", True)

        # TODO: check if this is still relevant
        # WARNING: maybe striding is actually 0.036 ms based ???
        self.nSteps = int(10000 * 0.036 / self.windowSize)  # used in the encoder

        ### from units encoder params
        # MOVED TO DECODE CONFIG
        self.validCluWindow = 0.0005
        ### full encoder params
        self.nFeatures = kwargs.pop("nFeatures", 128)  # number of features after CNN
        self.isTransformer = (
            True
            if kwargs.get("isTransformer", None) is None
            else kwargs.get("isTransformer", None)
        )  # use transformer instead of LSTM
        self.nHeads = kwargs.pop(
            "nHeads", 4
        )  # number of attention heads in the transformer if used

        # changed after CSI - better scaleability + transformer pretraining?
        self.project_transformer = kwargs.pop("project_transformer", True)
        self.dim_factor = kwargs.pop("dim_factor", 1)
        self.sequence_output_dim = kwargs.pop("sequence_output_dim", None)
        if self.sequence_output_dim is None:
            self.sequence_output_dim = (
                self.nFeatures * self.dim_factor
                if self.project_transformer
                else self.nFeatures * self.nGroups
            )

        self.loss_type = kwargs.pop("loss_type", "wasserstein")  # or "wasserstein"

        default_lstm_layers = (
            2 if not self.isTransformer else 4
        )  # changed num_layers to 1 for a test
        self.lstmLayers = kwargs.pop("lstmLayers", default_lstm_layers)
        self.dropoutCNN = kwargs.pop("dropoutCNN", 0.15)
        self.lstmSize = kwargs.pop("lstmSize", 64)
        default_dropout_lstm = 0.15
        self.dropoutLSTM = kwargs.pop("dropoutLSTM", default_dropout_lstm)

        # if we dont expand the feature dimension before feeding to the transformer, we need to account for the nGroups factor
        self.ff_dim1 = kwargs.pop(
            "ff_dim1", self.sequence_output_dim * 4
        )  # first fully connected layer in Transformer arch dimension, the second must be the same as the input dim for the skip connection

        self.GaussianHeatmap = kwargs.pop("GaussianHeatmap", True)
        self.use_multi_token_density = kwargs.pop("use_multi_token_density", False)

        assert self.GaussianHeatmap or not self.use_multi_token_density, (
            "use_multi_token_density can only be used with GaussianHeatmap"
        )

        self.GaussianGridSize = kwargs.pop("GaussianGridSize", DEFAULT_GRIDSIZE)
        self.GaussianSigma = kwargs.pop(
            "GaussianSigma", 0.08
        )  # 1/44 ~= 0.023, so it should cover ~3 bins if gris size is 45*45
        # if grid size is 30*30, then 0.05 should cover ~1.5 bins
        self.GaussianEps = kwargs.pop("GaussianEps", 1e-6)
        self.GaussianNeg = -50  # value for forbidden zones in the heatmap

        # if using transformer, we need to set 2 other dense layers output (after the multihead attention blocks)
        if self.GaussianHeatmap:
            default_transformer_dense1 = int(
                self.GaussianGridSize[0] * self.GaussianGridSize[1] / 4
            )
            default_transformer_dense2 = int(
                self.GaussianGridSize[0] * self.GaussianGridSize[1] / 2
            )
        else:
            default_transformer_dense1 = int(self.nFeatures * self.dim_factor / 4)
            default_transformer_dense2 = int(self.nFeatures * self.dim_factor / 8)

        self.TransformerDenseSize1 = kwargs.pop(
            "TransformerDense1", default_transformer_dense1
        )
        self.TransformerDenseSize2 = kwargs.pop(
            "TransformerDense2", default_transformer_dense2
        )

        self.nDenseLayers = kwargs.pop(
            "nDenseLayers", 2
        )  # number of dense layers in the network

        # TODO: check if this is still relevant
        # we might want to introduce some Adam or stuff like that - update : RMSProp quite good
        self.learningRates = kwargs.pop("learningRates", [0.001])

        self.optimizer = kwargs.pop("optimizer", "adam")  # TODO: not implemented yet

        self.OversamplingResampling = kwargs.pop("OversamplingResampling", True)

        self.lossActivation = None  # activation function for the loss layer
        self.featureActivation = kwargs.pop(
            "featureActivation",
            None,
        )  # activation function for the features (last dense layer before output)

        # TODO: put it in a function
        self.loss = kwargs.pop(
            "loss", "huber"
        )  # "mse" or "huber" or "msle" or "logcosh" or "mse_plus_msle"
        if self.target.lower() == "direction":
            self.loss = "binary_crossentropy"

        self.column_losses = {
            "0": "cyclic_mae"
            if "head" in self.target.lower()
            else "binary_crossentropy",
            "1": self.loss,
        }
        self.heatmap_weight = kwargs.pop("heatmap_weight", 1.0)
        self.others_weight = kwargs.pop("other_weight", 0.5)

        self.column_weights = (
            {"0": 0.5, "1": 0.5} if "direction" in self.target.lower() else {}
        )
        self.merge_columns = []
        self.merge_losses = []
        self.merge_weights = []

        if self.target.lower() == "posandheaddirectionandspeed":
            self.column_losses = {
                "0": "huber",
                "1": "huber",
                "2": "cyclic_mae",
                "3": "mae",
            }
            self.column_weights = {
                "0": 0.6,
                "1": 0.6,
                "2": 0.3,
                "3": 0.3,
            }
        self.denseweight = kwargs.pop(
            "denseweight", True
        )  # dense weight loss for dataset imbalance
        self.denseweightAlpha = 0.8

        self.mutual_info_method = kwargs.pop(
            "mutual_info_method", "shannon"
        )  # "skaggs" or "I_spike" or shannon or I_sec

        # self.transform = "log"  # "log" or "sqrt" or None
        self.transform_w_log = kwargs.pop(
            "transform_w_log", False
        )  # "log" or "sqrt" or None
        self.delta = (
            0.01  # for the huber loss - roughly the random prediction threshold
        )
        self.alpha = 5  # for combined loss mse + msle

        self.reduce_lr_on_plateau = kwargs.pop("reduce_lr_on_plateau", True)

        self.reduce_dense = kwargs.pop("reduce_dense", None)
        self.no_cnn = kwargs.pop("no_cnn", False)

        # contrastive loss parameters
        self.contrastive_loss = kwargs.pop("contrastive_loss", False)
        self.contrastive_weight = kwargs.pop("contrastive_weight", 0.8)
        self.contrastive_dim = kwargs.pop("contrastive_dim", 64)
        self.temperature = kwargs.pop("temperature", 0.07)
        self.sigma_contrastive = kwargs.pop("sigma_contrastive", 0.03)

        self.use_conv2d = kwargs.pop("use_conv2d", False)
        self.use_group_attention_fusion = kwargs.pop(
            "use_group_attention_fusion", False
        )
        self.high_rad = kwargs.pop(
            "high_rad", 2 * np.pi
        )  # for cyclic variables in the loss function

        self.usingMixedPrecision = kwargs.pop("usingMixedPrecision", True)
        # According to tf tutorials, we can allow mixed precision in most layers
        # except the output for unclear reasons linked to gradient computations
        self.normalize_in_pipeline = kwargs.pop("normalize_in_pipeline", True)
        # whether to normalize spike groups during the data pipeline (set to true) or during the spikeNet layer norm (false)

        self.learnable_contrastive_temperature = kwargs.pop(
            "learnable_contrastive_temperature", True
        )

        ## Oversampling/dataAugmentation parameters
        self.oversampling_stride = kwargs.pop(
            "oversampling_stride", 3
        )  # the finesse of the grid to check maze uniformity
        self.oversampling_target_percentile = kwargs.pop(
            "oversampling_target_percentile", 95.0
        )  # target percentile for repeats
        self.oversampling_max_repeat = kwargs.pop(
            "oversampling_max_repeat", 3
        )  # maximum number of repeats for a given sample

        self.use_vq_bottleneck = kwargs.pop("use_vq_bottleneck", True)
        self.use_diversity_loss = kwargs.pop("use_diversity_loss", False)
        self.use_waveform_autoencoder = kwargs.pop("use_waveform_autoencoder", True)

        self.positional_encoding_type = kwargs.pop(
            "positional_encoding_type", "ordinal"
        )

    def save_params_to_json(self):
        """
        Save the experimentation parameters to a json file in the results folder.
        Is called in the main func.
        Should not be mistaken with the generate_json function for the ann, which is
        called to save the julia thresholds in the datPath.
        """
        if not os.path.isdir(os.path.abspath(self.resultsPath)):
            os.makedirs(self.resultsPath, exist_ok=True)
        dict_params = vars(self).copy()
        # datahelper is not serializable, so we remove it
        dict_params.pop("helper")
        # remove the helper methods from the dict
        dict_params = {
            k: v
            for k, v in dict_params.items()
            if not callable(v) and not k.startswith("_")
        }
        with open(os.path.join(self.resultsPath, "params.json"), "w") as f:
            json.dump(dict_params, f, cls=NumpyEncoder)

    def _copy_from_helper(self, helper):
        """Copy all attributes from a DataHelper instance"""
        # Copy all attributes from the helper
        for attr_name in dir(helper):
            if attr_name.startswith("_") or attr_name in ["load", "save"]:
                continue
            if attr_name in self.__dict__:
                continue  # Skip attributes that already exist in self
            try:
                setattr(self, attr_name, getattr(helper, attr_name))
            except AttributeError:
                pass  # Skip methods that can't be copied

    def _delete_attr_from_helper(self, helper):
        """Delete all attributes that originate from a DataHelper instance"""
        # Copy all attributes from the helper
        for attr_name in dir(helper):
            if attr_name.startswith("_") or attr_name in ["load", "save"]:
                continue
            try:
                delattr(self, attr_name)
            except AttributeError:
                pass  # Skip methods that can't be copied

    def __str__(self):
        """
        String representation of the Params object.
        """
        return (
            f"Params(\n"
            f"  nEpochs={self.nEpochs},\n"
            f"  phase={self.phase},\n"
            f"  batch_size={self.batch_size},\n"
            f"  windowSize={self.windowSize},\n"
            f"  nGroups={self.nGroups},\n"
            f"  dimOutput={self.dimOutput},\n"
            f"  originalDimOutput={self.originalDimOutput},\n"
            f"  nChannelsPerGroup={self.nChannelsPerGroup},\n"
            f"  target='{self.target}',\n"
            f"  resultsPath='{self.resultsPath}'\n"
            f")"
        )

    def __repr__(self):
        """
        Representation of the Params object.
        """
        return self.__str__()

    @classmethod
    def load(cls, path):
        cls._skip_new = True
        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
        except (IsADirectoryError, FileNotFoundError, EOFError):
            with open(os.path.join(path, "Parameters.pkl"), "rb") as f:
                obj = pickle.load(f)
        finally:
            cls._skip_new = False
        setattr(obj, "_loaded_from_pickle", True)
        return obj


def save_project_to_pickle(project, output=None, force=False):
    if output is None:
        output = os.path.join(
            project.experimentPath, f"Project_{int(project.windowSize * 1000)}.pkl"
        )
    if not force and os.path.isfile(os.path.join(os.path.expanduser(output))):
        print(f"Pickle already exists at {output}, skipping save.")
        return
    with open(os.path.join(os.path.expanduser(output)), "wb") as f:
        pickle.dump(
            project,
            f,
            pickle.HIGHEST_PROTOCOL,
        )


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame) or isinstance(obj, pd.Series):
            return obj.to_dict()
        if (
            isinstance(obj, np.integer)
            or isinstance(obj, np.int32)
            or isinstance(obj, np.int64)
        ):
            return int(obj)
        if (
            isinstance(obj, np.floating)
            or isinstance(obj, np.float32)
            or isinstance(obj, np.float64)
        ):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


class SpatialConstraintsMixin:
    """
    Mixin class to provide unified spatial constraints for both Bayesian and ANN decoders
    """

    def __init__(
        self, grid_size=DEFAULT_GRIDSIZE, maze_params=None, device="CPU", **kwargs
    ):
        import tensorflow as tf

        from neuroencoders.utils.management import manage_devices

        self.device = manage_devices(
            device, set_memory_growth=kwargs.pop("set_memory_growth", True)
        )
        self.grid_size = grid_size
        self.GRID_H, self.GRID_W = grid_size

        with tf.device(self.device):
            # Create coordinate grids (both numpy and tensorflow versions)
            self._setup_coordinate_grids()

            # Setup spatial constraints
            self.maze_params_dict = self._extract_maze_boundaries(maze_params)
            self.forbid_mask_np, self.forbid_mask_tf = self._create_spatial_masks()

            # Added for unified NN operations
            self.common_eps = tf.constant(1e-8, dtype=tf.float32)
            self.common_neg = tf.constant(-1e5, dtype=tf.float32)

    def gaussian_heatmap_targets_tf(self, pos_batch, sigma=0.05):
        """
        Generate Gaussian target heatmap for a batch of [x, y] positions.
        """
        import tensorflow as tf

        with tf.device(self.device):
            pos_batch = tf.cast(pos_batch, tf.float32)
            X = self.Xc_tf[None]  # [1, H, W]
            Y = self.Yc_tf[None]

            dx = pos_batch[:, 0][:, None, None] - X
            dy = pos_batch[:, 1][:, None, None] - Y
            gauss = tf.exp(-(dx**2 + dy**2) / (2 * sigma**2))

            # Apply spatial mask
            allowed_mask = self.get_allowed_mask(use_tensorflow=True)
            gauss *= allowed_mask

            # Normalize across grid
            gauss_sum = tf.reduce_sum(gauss, axis=[1, 2], keepdims=True)
            gauss = tf.where(
                gauss_sum > self.common_eps,
                gauss / (gauss_sum + self.common_eps),
                gauss / (tf.reduce_sum(allowed_mask) + self.common_eps + 1e-9),
            )
            return gauss

    def windowed_soft_argmax(self, probs, window_size=5):
        """
        Refines position to sub-pixel precision in normalized [0, 1] space.
        probs: (B, H, W) tensor
        """
        import tensorflow as tf

        with tf.device(self.device):
            B = tf.shape(probs)[0]
            H, W = self.GRID_H, self.GRID_W

            # 1. Get the Hard Argmax Pixel Indices
            flat_probs = tf.reshape(probs, [B, -1])
            idx = tf.argmax(flat_probs, axis=-1)
            py = tf.cast(idx // W, tf.int32)
            px = tf.cast(idx % W, tf.int32)

            # 2. Create relative pixel offsets (e.g., -5 to 5)
            r = window_size // 2
            offsets = tf.range(-r, r + 1, dtype=tf.int32)
            yy_off, xx_off = tf.meshgrid(offsets, offsets, indexing="ij")  # (ws, ws)

            # 3. Calculate absolute pixel coordinates for the window
            yy_abs = py[:, None, None] + yy_off[None, :, :]
            xx_abs = px[:, None, None] + xx_off[None, :, :]

            # 4. Clip to stay within grid bounds [0, 44]
            yy_clipped = tf.clip_by_value(yy_abs, 0, H - 1)
            xx_clipped = tf.clip_by_value(xx_abs, 0, W - 1)

            # 5. Gather indices for gather_nd
            batch_indices = tf.tile(
                tf.range(B)[:, None, None], [1, window_size, window_size]
            )
            indices = tf.stack([batch_indices, yy_clipped, xx_clipped], axis=-1)

            # 6. Gather Probs AND Normalized Coordinates for the window
            # This is the "Fix": we pull from your [0, 1] meshes (Xc, Yc)
            w_probs = tf.gather_nd(probs, indices)
            w_xc = tf.gather_nd(tf.tile(self.Xc_tf[None], [B, 1, 1]), indices)
            w_yc = tf.gather_nd(tf.tile(self.Yc_tf[None], [B, 1, 1]), indices)

            # 7. Local Re-normalization of probabilities within the window
            w_probs_norm = w_probs / (
                tf.reduce_sum(w_probs, axis=[1, 2], keepdims=True) + 1e-8
            )
            w_xc = tf.cast(w_xc, w_probs_norm.dtype)
            w_yc = tf.cast(w_yc, w_probs_norm.dtype)

            # 8. Compute refined Center of Mass in [0, 1] space
            refined_x = tf.reduce_sum(w_probs_norm * w_xc, axis=[1, 2])
            refined_y = tf.reduce_sum(w_probs_norm * w_yc, axis=[1, 2])

            return refined_x, refined_y

    def decode_and_uncertainty_tf(
        self, logits_hw, mode="soft_argmax", return_probs=False
    ):
        """
        Unified decoding logic for Gaussian heatmaps.
        Automatically handles single-token (Batch, ...) and multi-token (Batch, K, ...) inputs.
        Symbolic-safe using Keras Ops.
        """
        import tensorflow as tf
        from keras import ops as kops

        with tf.device(self.device):
            # Static shape for rank checking during compilation
            shape_static = logits_hw.shape
            rank = len(shape_static)

            # Dynamic shape for runtime dimension slicing
            shape_dyn = kops.shape(logits_hw)
            H, W = self.GRID_H, self.GRID_W

            # 1. Detect multi-step K dimension and flatten into the Batch dimension
            is_multistep = False
            if rank == 4:
                # Shape: (Batch, K, H, W)
                is_multistep = True
                B, K = shape_dyn[0], shape_dyn[1]
                logits_flat_batch = kops.reshape(logits_hw, [-1, H, W])
            elif rank == 3 and shape_static[-1] == H * W:
                # Shape: (Batch, K, H*W)
                is_multistep = True
                B, K = shape_dyn[0], shape_dyn[1]
                logits_flat_batch = kops.reshape(logits_hw, [-1, H, W])
            elif rank == 2:
                # Shape: (Batch, H*W)
                B = shape_dyn[0]
                logits_flat_batch = kops.reshape(logits_hw, [-1, H, W])
            else:
                # Shape: (Batch, H, W)
                B = shape_dyn[0]
                logits_flat_batch = logits_hw

            # B_eff is now (Batch * K) if multistep, or just (Batch) if single step
            B_eff = kops.shape(logits_flat_batch)[0]

            # 2. Mask forbidden
            masked_logits = kops.where(
                self.forbid_mask_tf[None] > 0, self.common_neg, logits_flat_batch
            )

            # Softmax over grid
            probs_flat = kops.softmax(
                kops.reshape(masked_logits, [B_eff, H * W]), axis=-1
            )
            probs = kops.reshape(probs_flat, [B_eff, H, W])

            # Renormalize (safety)
            allowed_mask = self.get_allowed_mask(use_tensorflow=True)
            allowed_mask = kops.cast(allowed_mask, dtype=probs.dtype)
            probs_allowed = probs * allowed_mask
            sum_p = kops.sum(probs_allowed, axis=[1, 2], keepdims=True)
            probs_allowed /= sum_p + kops.cast(
                self.common_eps, dtype=probs_allowed.dtype
            )

            # 3. Decode Coordinates
            if mode == "expectation":
                ex = kops.sum(probs_allowed * self.Xc_tf[None], axis=[1, 2])
                ey = kops.sum(probs_allowed * self.Yc_tf[None], axis=[1, 2])
            elif mode == "argmax":
                idx = kops.argmax(kops.reshape(probs_allowed, [B_eff, H * W]), axis=-1)
                ex = kops.take(kops.reshape(self.Xc_tf, [-1]), idx, axis=0)
                ey = kops.take(kops.reshape(self.Yc_tf, [-1]), idx, axis=0)
            elif mode == "soft_argmax":
                ex, ey = self.windowed_soft_argmax(probs_allowed)
            else:
                raise ValueError(
                    f"Invalid mode {mode}, choose 'expectation' or 'argmax' or 'soft_argmax'"
                )

            ex = kops.cast(ex, dtype=probs_allowed.dtype)
            ey = kops.cast(ey, dtype=probs_allowed.dtype)
            self.Xc_tf = kops.cast(self.Xc_tf, dtype=probs_allowed.dtype)
            self.Yc_tf = kops.cast(self.Yc_tf, dtype=probs_allowed.dtype)
            self.common_eps = kops.cast(self.common_eps, dtype=probs_allowed.dtype)

            # 4. Variance
            varx = kops.sum(
                probs_allowed * kops.square(self.Xc_tf[None] - ex[:, None, None]),
                axis=[1, 2],
            )
            vary = kops.sum(
                probs_allowed * kops.square(self.Yc_tf[None] - ey[:, None, None]),
                axis=[1, 2],
            )
            var = varx + vary

            # 5. Max probability (confidence) & Normalized Entropy
            maxp = kops.max(probs_flat, axis=1)

            H_entropy = -kops.sum(
                probs_flat * kops.log(probs_flat + self.common_eps), axis=1
            )
            n_allowed = kops.sum(allowed_mask)
            Hn = H_entropy / kops.log(n_allowed + self.common_eps)

            xy = kops.stack([ex, ey], axis=-1)

            # 6. Restore K dimension if it was flattened
            if is_multistep:
                xy = kops.reshape(xy, [B, K, 2])
                maxp = kops.reshape(maxp, [B, K])
                Hn = kops.reshape(Hn, [B, K])
                var = kops.reshape(var, [B, K])
                probs_allowed = kops.reshape(probs_allowed, [B, K, H, W])

            if return_probs:
                return xy, maxp, Hn, var, probs_allowed
            else:
                return xy, maxp, Hn, var

    def _setup_coordinate_grids(self):
        """Create coordinate grids for both numpy and tensorflow"""
        import tensorflow as tf

        # Numpy version (for Bayesian decoder)
        x_cent_np = np.linspace(0.5 / self.GRID_W, 1 - 0.5 / self.GRID_W, self.GRID_W)
        y_cent_np = np.linspace(0.5 / self.GRID_H, 1 - 0.5 / self.GRID_H, self.GRID_H)
        self.Xc_np, self.Yc_np = np.meshgrid(x_cent_np, y_cent_np, indexing="xy")

        with tf.device(self.device):
            # TensorFlow version (for ANN decoder)
            x_cent_tf = tf.linspace(
                0.5 / self.GRID_W, 1 - 0.5 / self.GRID_W, self.GRID_W
            )
            y_cent_tf = tf.linspace(
                0.5 / self.GRID_H, 1 - 0.5 / self.GRID_H, self.GRID_H
            )
            self.Xc_tf, self.Yc_tf = tf.meshgrid(x_cent_tf, y_cent_tf, indexing="xy")

    def _setup_linear_coordinate_grids(self, l_function, num_1d_bins=40):
        """Create coordinate grids for both numpy and tensorflow"""
        import tensorflow as tf

        self.num_1d_bins = num_1d_bins
        grid_points_2d = np.stack([self.Xc_np.flatten(), self.Yc_np.flatten()], axis=-1)
        _, linear_pos = l_function(grid_points_2d)
        l_min = np.min(linear_pos)
        l_max = np.max(linear_pos)

        if l_max > l_min:
            l_norm = (linear_pos - l_min) / (l_max - l_min)
        else:
            l_norm = np.zeros_like(linear_pos)

        l_indices = np.floor(l_norm * self.num_1d_bins).astype(np.int32)
        l_indices = np.clip(l_indices, 0, self.num_1d_bins - 1)
        l_indices[np.isnan(l_indices)] = 0
        with tf.device(self.device):
            self.L_indices_flat = tf.constant(l_indices, dtype=tf.int32)

    def _decode_1d_density(self, logits_hw):
        import tensorflow as tf
        from keras import ops as kops

        # Static shape for rank checking during compilation
        shape_static = logits_hw.shape
        rank = len(shape_static)

        # Dynamic shape for runtime dimension slicing
        shape_dyn = kops.shape(logits_hw)
        H, W = self.GRID_H, self.GRID_W

        # 1. Detect multi-step K dimension and flatten into the Batch dimension
        if rank == 4:
            # Shape: (Batch, K, H, W)
            _B, _K = shape_dyn[0], shape_dyn[1]
            logits_flat_batch = kops.reshape(logits_hw, [-1, H, W])
        elif rank == 3 and shape_static[-1] == H * W:
            # Shape: (Batch, K, H*W)
            _B, _K = shape_dyn[0], shape_dyn[1]
            logits_flat_batch = kops.reshape(logits_hw, [-1, H, W])
        elif rank == 2:
            # Shape: (Batch, H*W)
            shape_dyn[0]
            logits_flat_batch = kops.reshape(logits_hw, [-1, H, W])
        else:
            # Shape: (Batch, H, W)
            shape_dyn[0]
            logits_flat_batch = logits_hw

        B_eff = kops.shape(logits_flat_batch)[0]

        masked_logits = kops.where(
            self.forbid_mask_tf[None] > 0, self.common_neg, logits_flat_batch
        )
        probs_flat = kops.softmax(kops.reshape(masked_logits, [B_eff, H * W]), axis=-1)
        probs = kops.reshape(probs_flat, [B_eff, H, W])

        allowed_mask = self.get_allowed_mask(use_tensorflow=True)
        probs_allowed = probs * allowed_mask
        sum_p = kops.sum(probs_allowed, axis=[1, 2], keepdims=True)
        probs_allowed /= sum_p + self.common_eps

        # Flatten the allowed probabilities: shape (B_eff, H*W)
        p_flat = kops.reshape(probs_allowed, [B_eff, H * W])

        # Transpose to (H*W, B_eff) so segment_sum processes the spatial dimension
        p_flat_t = tf.transpose(p_flat)

        # Aggregate 2D pixels into their corresponding 1D bins
        # Result shape: (num_1d_bins, B_eff)
        density_1d_t = tf.math.unsorted_segment_sum(
            data=p_flat_t,
            segment_ids=self.L_indices_flat,
            num_segments=self.num_1d_bins,
        )

        # Transpose back to (B_eff, num_1d_bins)
        density_1d = tf.transpose(density_1d_t)

        return density_1d

    def get_spatial_config(self):
        """Return spatial config for serialization"""
        return {
            "grid_size": self.grid_size,
            "maze_params": self.maze_params_dict,
        }

    def get_config(self):
        """Return config for serialization"""
        base_config = super().get_config() if hasattr(super(), "get_config") else {}
        spatial_config = self.get_spatial_config()
        return {**base_config, **spatial_config}

    @classmethod
    def from_config(cls, config):
        """Create instance from config"""
        grid_size = config.get("grid_size", DEFAULT_GRIDSIZE)
        maze_params = config.get("maze_params", None)
        if isinstance(maze_params, dict) and all(
            k in maze_params for k in ("class_name", "config", "dtype")
        ):
            # means maze_params is actually a serialized tensor/array, we need to deserialize it
            maze_params = np.array(maze_params["config"]["value"])
        return cls(grid_size=grid_size, maze_params=maze_params)

    def _extract_maze_boundaries(self, maze_params=None) -> Dict[str, float]:
        """
        Extract maze boundaries from provided parameters or default coordinates.
        Args:
            maze_params (dict or array-like): If dict, should contain keys:
                'x_min', 'x_max', 'y_min', 'y_max', 'gap_x_min', 'gap_x_max', 'gap_y_min'.
                If array-like, should be an array of shape (N, 2) with (x, y) coordinates.
                If None, defaults to predefined MAZE_COORDS.
        Returns:
            dict: Extracted maze boundaries.
        """
        if isinstance(maze_params, dict) and all(
            k in maze_params for k in ("class_name", "config")
        ):
            # means maze_params is actually a serialized tensor/array, we need to deserialize it
            maze_params = np.array(maze_params["config"]["value"])

        if maze_params is None or not isinstance(maze_params, dict):
            if maze_params is not None:
                maze_coords = np.array(maze_params)
            else:
                maze_coords = MAZE_COORDS
            maze_params = {
                "x_min": maze_coords[:, 0].min(),
                "x_max": maze_coords[:, 0].max(),
                "y_min": maze_coords[:, 1].min(),
                "y_max": maze_coords[:, 1].max(),
                "gap_x_min": maze_coords[-2, 0],
                "gap_x_max": maze_coords[-4, 0],
                "gap_y_min": maze_coords[-3, 1],
            }
        elif isinstance(maze_params, dict):
            required_keys = [
                "x_min",
                "x_max",
                "y_min",
                "y_max",
                "gap_x_min",
                "gap_x_max",
                "gap_y_min",
            ]
            if not all(key in maze_params for key in required_keys):
                print(
                    f"Provided maze_params dict is missing required keys. Found keys: {maze_params.keys()}"
                )
                raise ValueError(f"maze_params dict must contain keys: {required_keys}")
        return maze_params

    def _create_spatial_masks(self) -> Tuple:
        """Create spatial constraint masks for both numpy and tensorflow"""
        import tensorflow as tf
        # Create forbidden region mask
        # Note: Using your original logic where FORBID=1 means forbidden

        # Numpy version
        forbid_np = (
            (self.Xc_np > self.maze_params_dict["gap_x_min"])
            & (self.Xc_np < self.maze_params_dict["gap_x_max"])
            & (self.Yc_np <= self.maze_params_dict["gap_y_min"])
        ).astype(np.float32)

        with tf.device(self.device):
            # TensorFlow version
            forbid_tf = tf.cast(
                (self.Xc_tf > self.maze_params_dict["gap_x_min"])
                & (self.Xc_tf < self.maze_params_dict["gap_x_max"])
                & (self.Yc_tf <= self.maze_params_dict["gap_y_min"]),
                tf.float32,
            )

        self.MAZE_COORDS = np.array(
            [
                [self.maze_params_dict["x_min"], self.maze_params_dict["y_min"]],
                [self.maze_params_dict["x_min"], self.maze_params_dict["y_max"]],
                [self.maze_params_dict["x_max"], self.maze_params_dict["y_max"]],
                [self.maze_params_dict["x_max"], self.maze_params_dict["y_min"]],
                [
                    self.maze_params_dict["gap_x_max"],
                    self.maze_params_dict["y_min"],
                ],
                [
                    self.maze_params_dict["gap_x_max"],
                    self.maze_params_dict["gap_y_min"],
                ],
                [
                    self.maze_params_dict["gap_x_min"],
                    self.maze_params_dict["gap_y_min"],
                ],
                [
                    self.maze_params_dict["gap_x_min"],
                    self.maze_params_dict["y_min"],
                ],
                [self.maze_params_dict["x_min"], self.maze_params_dict["y_min"]],
            ]
        )
        # give only corner points in [[x_min, x_max], [y_min, y_max]] format for compatibility with bayes decoder
        self.ZONEDEF = np.array(
            [
                [
                    [
                        self.maze_params_dict["x_min"],
                        self.maze_params_dict["gap_x_min"],
                    ],
                    [self.maze_params_dict["y_min"], 0.4],
                ],  # zone shock
                [
                    [
                        self.maze_params_dict["x_min"],
                        self.maze_params_dict["gap_x_min"],
                    ],
                    [0.4, self.maze_params_dict["gap_y_min"]],
                ],  # zone shock center
                [
                    [
                        self.maze_params_dict["x_min"],
                        self.maze_params_dict["gap_x_min"],
                    ],
                    [
                        self.maze_params_dict["gap_y_min"],
                        self.maze_params_dict["y_max"],
                    ],
                ],  # zone shock FAR
                [
                    [
                        self.maze_params_dict["gap_x_min"],
                        self.maze_params_dict["gap_x_max"],
                    ],
                    [
                        self.maze_params_dict["gap_y_min"],
                        self.maze_params_dict["y_max"],
                    ],
                ],  # zone center
                [
                    [
                        self.maze_params_dict["gap_x_max"],
                        self.maze_params_dict["x_max"],
                    ],
                    [
                        self.maze_params_dict["gap_y_min"],
                        self.maze_params_dict["y_max"],
                    ],
                ],  # zone safe FAR
                [
                    [
                        self.maze_params_dict["gap_x_max"],
                        self.maze_params_dict["x_max"],
                    ],
                    [0.4, self.maze_params_dict["gap_y_min"]],
                ],  # zone safe center
                [
                    [
                        self.maze_params_dict["gap_x_max"],
                        self.maze_params_dict["x_max"],
                    ],
                    [self.maze_params_dict["y_min"], 0.4],
                ],  # zone safe
            ]
        )

        return forbid_np, forbid_tf

    def get_allowed_mask(self, use_tensorflow=False):
        """Get allowed mask"""
        if use_tensorflow:
            return 1.0 - self.forbid_mask_tf
        else:
            return 1.0 - self.forbid_mask_np

    def remove_isolated_zeros(self, forbid_mask, occ):
        # Apply same zero-count bin removal logic as bayes occupation map
        # Identify zero-count bins in allowed regions
        allowed_mask = ~forbid_mask
        zero_threshold = (
            np.mean(occ[allowed_mask & (occ > 0)]) * 0.1
            if np.any(allowed_mask & (occ > 0))
            else 0
        )

        # identiy problematic zones
        low_density = (occ < zero_threshold) & allowed_mask

        # Expand forbidden zones by 1 pixel
        from scipy import ndimage

        structure = ndimage.generate_binary_structure(2, 2)  # 8-connectivity
        expanded_forbidden = ndimage.binary_dilation(
            forbid_mask, structure=structure, iterations=5
        )

        # Remove low-density bins adjacent to forbidden zones
        problematic_bins = low_density & expanded_forbidden
        forbid_mask = forbid_mask | problematic_bins  # Update forbidden mask
        occ[problematic_bins] = 0.0

        self.update_allowed_mask(forbid_mask)
        return forbid_mask, occ

    def update_allowed_mask(self, forbid_mask):
        import tensorflow as tf

        with tf.device(self.device):
            self.forbid_mask_np = forbid_mask.astype(
                np.float32
            )  # dynamic update for ANN
            self.forbid_mask_tf = tf.cast(
                forbid_mask, tf.float32
            )  # dynamic update for ANN

    def get_allowed_mask_for_bin_size(self, w, h):
        """
        Get allowed mask for a given bin size (eg for place fields, oversampling, etc.)
        """
        Xc = np.linspace(0.5 / w, 1 - 0.5 / w, w)
        Yc = np.linspace(0.5 / h, 1 - 0.5 / h, h)
        Xc_grid, Yc_grid = np.meshgrid(Xc, Yc, indexing="xy")
        forbid_mask = (
            (Xc_grid > self.maze_params_dict["gap_x_min"])
            & (Xc_grid < self.maze_params_dict["gap_x_max"])
            & (Yc_grid <= self.maze_params_dict["gap_y_min"])
        ).astype(np.float32)
        return (1.0 - forbid_mask).astype(bool)


class TuningCurvesPlotter:
    """
    A simple shared module to compute and plot tuning curves, that can be used across different figure classes. The main idea is to have a consistent way to compute and plot tuning curves, and to be able to reuse the same code across different figures. This is especially useful for the linear tuning curves, which are used in several figures and need to be ordered in a consistent way.
    """

    def _get_preferred_positions(
        self,
        tuning_curves: List[np.ndarray] | np.ndarray,
        bin_edges: np.ndarray,
        smooth_sigma: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes the preferred positions by finding the argmax of a Gaussian-smoothed
        tuning curve. This avoids the "center of mass" artifact in non-linear or
        multi-peak environments while remaining robust to single-bin noise spikes.

        Args:
            smooth_sigma (float): Standard deviation for Gaussian kernel. Higher
                                  values mean more smoothing.
        """
        tuning_curves = np.array(tuning_curves)
        # Calculate the center of each bin
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

        preferred_linear_positions = []
        for curve in tuning_curves:
            if np.any(curve > 0):
                # Smooth the curve to ignore noisy single-bin spikes
                smoothed_curve = gaussian_filter1d(curve, sigma=smooth_sigma)

                # Take the argmax of the smoothed curve
                peak_idx = np.argmax(smoothed_curve)
                preferred_linear_positions.append(bin_centers[peak_idx])
            else:
                # Default to start of track if neuron doesn't fire
                preferred_linear_positions.append(bin_centers[0])

        preferred_linear_positions = np.array(preferred_linear_positions)
        sort_indices = np.argsort(preferred_linear_positions)

        return preferred_linear_positions, sort_indices

    def normalize_tuning_curves(self, matrix, method="minmax", return_cmap=False):
        """
        Normalize the tuning curves using either Z-score or Min-Max normalization.
        The normalization is done per neuron (row-wise) to preserve the relative tuning shape of each neuron. The method can be specified as "z-score" for Z-score normalization or "minmax" for Min-Max normalization. The function also returns appropriate colormap and normalization settings for plotting based on the chosen method.
        """
        import matplotlib.colors as mcolors

        if method is None:
            method = "minmax"
        method = method.lower()
        matrix = np.array(matrix)
        is_flat = matrix.sum(1) == 0
        matrix[is_flat] = (
            np.nan
        )  # Set flat neurons to NaN to avoid affecting normalization
        find_nans = np.isnan(matrix)
        try:
            if method == "z-score":
                # Safe Z-score normalization per neuron (row-wise)
                mean_vals = np.nanmean(matrix, axis=1, keepdims=True)
                std_val = np.nanstd(matrix, axis=1, keepdims=True)
                fields = (matrix - mean_vals) / (std_val + 1e-8)

                # Plotting Setup for Z-Score
                cmap = "RdBu_r"
                v_lim = np.nanmin([np.nanpercentile(np.abs(fields), 99), 4])
                norm = mcolors.TwoSlopeNorm(vmin=-v_lim, vcenter=0, vmax=v_lim)
                cb_label = "Z-Scored FR"
            elif method == "minmax":
                # Min-Max normalization per neuron (row-wise)
                min_vals = np.nanmin(matrix, axis=1, keepdims=True)
                max_vals = np.nanmax(matrix, axis=1, keepdims=True)
                fields = (matrix - min_vals) / (max_vals - min_vals + 1e-8)

                # Plotting Setup for Min-Max
                cmap = "cmc.batlow"
                norm = mcolors.TwoSlopeNorm(
                    vmin=0, vcenter=np.nanmedian(fields), vmax=1
                )
                cb_label = "Normalized Firing Rate (0-1)"
            else:
                raise ValueError(
                    f"Unknown scaling method: {method}. Use 'z-score' or 'minmax'."
                )
        except Exception as e:
            raise ValueError(
                f"Normalization failed. Check the input matrix for NaNs or constant rows. Method: {method}. Error: {e}"
            )
        fields[find_nans] = np.nan

        if return_cmap:
            return fields, cmap, norm, cb_label
        return fields

    def plot_linear_tuning_curves(
        self,
        ordered_lin_place_fields,
        ax=None,
        **kwargs,
    ):
        from math import isclose

        import matplotlib.colors as mcolors

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        else:
            fig = ax.get_figure()

        calc_kwargs = dict(kwargs)
        cax = calc_kwargs.pop("cax", None)
        add_colorbar = calc_kwargs.pop("add_colorbar", True)
        normalize = calc_kwargs.pop("normalize", False)
        scaling_method = calc_kwargs.pop("scaling", "minmax")
        mask = calc_kwargs.pop("mask", None)
        title = calc_kwargs.pop("title", "Linear Tuning Curves")
        origin = kwargs.pop("origin", "lower")

        if normalize:
            fields, cmap, norm, cb_label = self.normalize_tuning_curves(
                ordered_lin_place_fields, method=scaling_method, return_cmap=True
            )
        else:
            fields = ordered_lin_place_fields
            cmap = "viridis"
            norm = mcolors.Normalize(vmin=np.min(fields), vmax=np.nanmax(fields))
            cb_label = "Firing Rate"
            if isclose(np.nanmin(fields), -1, rel_tol=1e-4) and isclose(
                np.nanmax(fields), 1, rel_tol=1e-4
            ):
                cmap = "RdBu_r"
                norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
                cb_label = "Normalized Firing Rate (-1 to 1)"
            elif isclose(np.nanmin(fields), 0, rel_tol=1e-4) and isclose(
                np.nanmax(fields), 1, rel_tol=1e-4
            ):
                cmap = "cmc.batlow"
                norm = mcolors.TwoSlopeNorm(
                    vmin=0, vcenter=np.nanmedian(fields), vmax=1
                )
                cb_label = "Normalized Firing Rate (0-1)"
            else:
                print(
                    f"Did not find any particular normalization pattern, min={np.nanmin(fields)}, max={np.nanmax(fields)}"
                )

        fields = fields[mask] if mask is not None else fields
        im = ax.imshow(
            fields,
            cmap,
            norm,
            origin=origin,
            extent=(0, 1, 0, fields.shape[0]),
            aspect="auto",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlabel("Linear Position")
        ax.set_ylabel(f"Neuron Index ({len(ordered_lin_place_fields)} neurons)")
        ax.set_title(title)
        if add_colorbar:
            if cax is not None:
                cbar = fig.colorbar(
                    im,
                    cax=cax,
                    label=cb_label,
                    orientation="horizontal",
                    location="bottom",
                )
            else:
                cbar = fig.colorbar(
                    im,
                    ax=ax,
                    label=cb_label,
                    location="bottom",
                    orientation="horizontal",
                )

            cbar.outline.set_visible(False)

        return im, cb_label

    def _compute_tuning_curves(self, **kwargs):
        return _compute_tuning_curves_for_result(self, **kwargs)

    def plot_global_vs_subpop_stability(
        self,
        analysis_data: dict,
        around: str,
        spatial_smooth_sigma: float = 1.5,
        path: Optional[str] = None,
    ):
        from neuroencoders.utils.wrappers import get_raw_pv_corr

        phase_build = "_training"

        # 1. Dynamically check neuron counts
        n_on = analysis_data["tuning_curves_on_subset"][phase_build].shape[0]
        n_neutral = analysis_data["tuning_curves_uninfluenced_subset"][
            phase_build
        ].shape[0]
        n_off = analysis_data["tuning_curves_off_subset"][phase_build].shape[0]
        n_all = analysis_data["tuning_curves_all_phases"][phase_build].shape[0]

        has_delayed = (
            "tuning_curves_delayed_on_subset" in analysis_data
            and phase_build in analysis_data["tuning_curves_delayed_on_subset"]
        )
        n_delayed = (
            analysis_data["tuning_curves_delayed_on_subset"][phase_build].shape[0]
            if has_delayed
            else 0
        )
        has_delayed = n_delayed > 0

        # Define labels
        on_label = f"ON Cells (n={n_on})"
        neutral_label = f"Neutral Cells (n={n_neutral})"
        off_label = f"OFF Cells (n={n_off})"
        all_label = f"ALL Neurons (n={n_all})"
        delayed_label = f"Delayed ON Cells (n={n_delayed})" if has_delayed else ""

        def safe_smooth(arr):
            if arr is not None and len(arr) > 0 and arr.shape[0] > 0:
                return gaussian_filter1d(arr, sigma=spatial_smooth_sigma, axis=1)
            return np.empty(
                (0, arr.shape[1] if arr is not None and arr.ndim > 1 else 0)
            )

        def safe_pv_corr(base, curr):
            if base.shape[0] > 0 and curr.shape[0] > 0:
                res = get_raw_pv_corr(base, curr)
                return [v for v in res if not np.isnan(v)]
            return []

        def safe_stack(arrays):
            valid = [a for a in arrays if a is not None and a.shape[0] > 0]
            if len(valid) == 0:
                return np.empty((0, 0))
            return np.vstack(valid)

        # Smooth baselines
        tc_on_base = safe_smooth(analysis_data["tuning_curves_on_subset"][phase_build])
        tc_neu_base = safe_smooth(
            analysis_data["tuning_curves_uninfluenced_subset"][phase_build]
        )
        tc_off_base = safe_smooth(
            analysis_data["tuning_curves_off_subset"][phase_build]
        )
        tc_all_base = safe_smooth(
            analysis_data["tuning_curves_all_phases"][phase_build]
        )
        tc_del_base = (
            safe_smooth(analysis_data["tuning_curves_delayed_on_subset"][phase_build])
            if has_delayed
            else np.empty((0, 0))
        )

        data_rows = []

        # =========================================================
        # INTRA-SESSION TRAIN SPLIT CONTROL
        # =========================================================
        tc_all_h1 = safe_smooth(
            analysis_data["tuning_curves_all_phases_first_half"][phase_build]
        )
        tc_all_h2 = safe_smooth(
            analysis_data["tuning_curves_all_phases_second_half"][phase_build]
        )

        stab_all_ctrl = safe_pv_corr(tc_all_h1, tc_all_h2)
        for val in stab_all_ctrl:
            data_rows.append(
                {
                    "Phase": "TRAIN SPLIT",
                    "Cell Type": all_label,
                    "Stability (PV R)": val,
                }
            )

        # =========================================================
        # EXPERIMENTAL LONGITUDINAL PHASES
        # =========================================================
        for phase in ["cond", "post"]:
            if phase not in analysis_data["tuning_curves_all_phases"]:
                continue

            tc_on_curr = safe_smooth(analysis_data["tuning_curves_on_subset"][phase])
            tc_neu_curr = safe_smooth(
                analysis_data["tuning_curves_uninfluenced_subset"][phase]
            )
            tc_off_curr = safe_smooth(analysis_data["tuning_curves_off_subset"][phase])
            tc_all_curr = safe_smooth(analysis_data["tuning_curves_all_phases"][phase])
            tc_del_curr = (
                safe_smooth(analysis_data["tuning_curves_delayed_on_subset"][phase])
                if has_delayed
                else np.empty((0, 0))
            )

            stab_on = safe_pv_corr(tc_on_base, tc_on_curr)
            stab_neu = safe_pv_corr(tc_neu_base, tc_neu_curr)
            stab_off = safe_pv_corr(tc_off_base, tc_off_curr)
            stab_all = safe_pv_corr(tc_all_base, tc_all_curr)
            stab_del = safe_pv_corr(tc_del_base, tc_del_curr) if has_delayed else []

            # Lists for independent "Rest excl." sets
            neu_b = analysis_data["tuning_curves_uninfluenced_subset"][phase_build]
            neu_c = analysis_data["tuning_curves_uninfluenced_subset"][phase]
            on_b = analysis_data["tuning_curves_on_subset"][phase_build]
            on_c = analysis_data["tuning_curves_on_subset"][phase]
            off_b = analysis_data["tuning_curves_off_subset"][phase_build]
            off_c = analysis_data["tuning_curves_off_subset"][phase]

            del_b = (
                [analysis_data["tuning_curves_delayed_on_subset"][phase_build]]
                if has_delayed
                else []
            )
            del_c = (
                [analysis_data["tuning_curves_delayed_on_subset"][phase]]
                if has_delayed
                else []
            )

            # Rest excl. ON (Neutral + OFF + Delayed)
            tc_minus_on_base = safe_stack([neu_b, off_b] + del_b)
            tc_minus_on_curr = safe_stack([neu_c, off_c] + del_c)
            stab_minus_on = safe_pv_corr(
                safe_smooth(tc_minus_on_base), safe_smooth(tc_minus_on_curr)
            )

            # Rest excl. OFF (Neutral + ON + Delayed)
            tc_minus_off_base = safe_stack([neu_b, on_b] + del_b)
            tc_minus_off_curr = safe_stack([neu_c, on_c] + del_c)
            stab_minus_off = safe_pv_corr(
                safe_smooth(tc_minus_off_base), safe_smooth(tc_minus_off_curr)
            )

            # Rest excl. Neutral (ON + OFF + Delayed)
            tc_minus_neu_base = safe_stack([on_b, off_b] + del_b)
            tc_minus_neu_curr = safe_stack([on_c, off_c] + del_c)
            stab_minus_neu = safe_pv_corr(
                safe_smooth(tc_minus_neu_base), safe_smooth(tc_minus_neu_curr)
            )

            # Rest excl. Delayed ON
            if has_delayed:
                tc_minus_del_base = safe_stack([neu_b, on_b, off_b])
                tc_minus_del_curr = safe_stack([neu_c, on_c, off_c])
                stab_minus_del = safe_pv_corr(
                    safe_smooth(tc_minus_del_base), safe_smooth(tc_minus_del_curr)
                )
            else:
                stab_minus_del = []

            # Append results to rows
            phase_label = phase.upper()
            subpop_results = [
                (stab_on, on_label),
                (stab_neu, neutral_label),
                (stab_off, off_label),
                (stab_all, all_label),
                (stab_minus_on, "Rest excl. ON"),
                (stab_minus_off, "Rest excl. OFF"),
                (stab_minus_neu, "Rest excl. Neutral"),
            ]
            if has_delayed:
                subpop_results.extend(
                    [
                        (stab_del, delayed_label),
                        (stab_minus_del, "Rest excl. Delayed ON"),
                    ]
                )

            for vals, label in subpop_results:
                for val in vals:
                    data_rows.append(
                        {
                            "Phase": phase_label,
                            "Cell Type": label,
                            "Stability (PV R)": val,
                        }
                    )

        df_stab = pd.DataFrame(data_rows)
        if df_stab.empty:
            print("Warning: No stability metrics computed. Empty dataframe.")
            return

        # 3. Figure Layout Setup
        fig, ax = plt.subplots(figsize=(16, 8))

        hue_order = [all_label]
        if n_on > 0:
            hue_order.extend([on_label, "Rest excl. ON"])
        if has_delayed:
            hue_order.extend([delayed_label, "Rest excl. Delayed ON"])
        if n_off > 0:
            hue_order.extend([off_label, "Rest excl. OFF"])
        if n_neutral > 0:
            hue_order.extend([neutral_label, "Rest excl. Neutral"])

        palette_dict = {
            all_label: "#4d4d4d",
            on_label: "#ffcc00",
            "Rest excl. ON": "#ffe680",
            off_label: "#00ccff",
            "Rest excl. OFF": "#80e5ff",
            neutral_label: "#b3b3b3",
            "Rest excl. Neutral": "#d9d9d9",
        }
        if has_delayed:
            palette_dict[delayed_label] = "#ff6600"
            palette_dict["Rest excl. Delayed ON"] = "#ff9955"

        sns.boxplot(
            data=df_stab,
            x="Phase",
            y="Stability (PV R)",
            hue="Cell Type",
            hue_order=[h for h in hue_order if h in df_stab["Cell Type"].unique()],
            palette=palette_dict,
            ax=ax,
            width=0.75,
        )

        # 4. Pairwise Statistics Setup
        pairs = []
        for phase_id in ["COND", "POST"]:
            if phase_id not in df_stab["Phase"].unique():
                continue

            if n_on > 0:
                pairs.append(((phase_id, on_label), (phase_id, "Rest excl. ON")))
                pairs.append((("TRAIN SPLIT", all_label), (phase_id, on_label)))
            if n_off > 0:
                pairs.append(((phase_id, off_label), (phase_id, "Rest excl. OFF")))
                pairs.append((("TRAIN SPLIT", all_label), (phase_id, off_label)))
            if n_neutral > 0:
                pairs.append(
                    ((phase_id, neutral_label), (phase_id, "Rest excl. Neutral"))
                )
                pairs.append((("TRAIN SPLIT", all_label), (phase_id, neutral_label)))
            if has_delayed:
                pairs.append(
                    ((phase_id, delayed_label), (phase_id, "Rest excl. Delayed ON"))
                )
                pairs.append((("TRAIN SPLIT", all_label), (phase_id, delayed_label)))

        # Retain only pairs where both combinations actually have >= 3 observations in the dataframe
        def has_enough_data(phase, ctype):
            count = len(
                df_stab[(df_stab["Phase"] == phase) & (df_stab["Cell Type"] == ctype)]
            )
            return count >= 3

        valid_pairs = [
            p
            for p in pairs
            if has_enough_data(p[0][0], p[0][1]) and has_enough_data(p[1][0], p[1][1])
        ]

        if len(valid_pairs) > 0:
            try:
                annotator = Annotator(
                    ax,
                    valid_pairs,
                    data=df_stab,
                    x="Phase",
                    y="Stability (PV R)",
                    hue="Cell Type",
                    hue_order=[
                        h for h in hue_order if h in df_stab["Cell Type"].unique()
                    ],
                )
                annotator.configure(
                    test="Mann-Whitney", text_format="star", loc="inside"
                )
                annotator.apply_and_annotate()
            except Exception as e:
                print(f"Warning: Statannotations failed: {e}")

        ax.set_title(
            f"Dual-Dimension Representational Stability Analysis ({around.upper()})",
            fontsize=13,
            pad=15,
        )
        ax.set_xlabel(
            "Experimental Phases (Brackets denote targeted Within-Phase or Longitudinal baseline tests)",
            fontsize=11,
        )
        ax.set_ylabel("Population Vector Correlation (R)", fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(-0.4, 1.55)

        plt.tight_layout()
        if path is not None:
            os.makedirs(path, exist_ok=True)
            fig.savefig(
                os.path.join(path, f"dual_stability_stats_{around}.png"), dpi=300
            )
        plt.show()

    def plot_pv_correlation_with_block_control(
        self,
        analysis_data: Dict[str, Dict[str, np.ndarray]],
        spatial_smooth_sigma: float = 1.5,
        use_speed_filter: bool = True,
        path: Optional[str] = None,
    ):
        """Plots PV correlations across phases, using a middle-split block design

        on the training phase to control for intra-phase drift without temporal leakage.

        Assumes analysis_data contains the full spatial tuning matrices:
            analysis_data['true'][phase] -> shape: (neurons, spatial_bins)
            analysis_data['pred'][phase] -> shape: (neurons, spatial_bins)
        """
        from statannotations.Annotator import Annotator

        from neuroencoders.utils.wrappers import get_raw_pv_corr

        phase_build = "_training"
        phases = ["cond", "post"]

        # --- 1. Smooth the Full Active Phase Data ---
        smoothed_data = {}
        for key in ["true", "pred"]:
            smoothed_data[key] = {}
            for phase in [phase_build] + phases:
                smoothed_matrix = gaussian_filter1d(
                    analysis_data[key][phase], sigma=spatial_smooth_sigma, axis=1
                )
                if np.isnan(smoothed_matrix).any():
                    smoothed_matrix = np.nan_to_num(smoothed_matrix, nan=0.0)

                smoothed_data[key][phase] = smoothed_matrix

        data_rows = []

        # --- 2. Calculate Intra-Phase Baseline Stability (Block Control) ---
        # Instead of odd/even, we assume you have or can extract the first half and
        # second half of the training block to measure clean, un-leaked representational drift.
        # Note: If your dictionary already has 'true_first_half'/'true_second_half', use them.
        # Otherwise, ensure they are extracted from your loader without interleaving.

        # --- 2. Calculate Intra-Phase Baseline Stability (Unified Control Column) ---
        if (
            "true_first_half" in analysis_data
            and phase_build in analysis_data["true_first_half"]
        ):
            tc_true_1st = gaussian_filter1d(
                analysis_data["true_first_half"][phase_build],
                sigma=spatial_smooth_sigma,
                axis=1,
            )
            tc_true_2nd = gaussian_filter1d(
                analysis_data["true_second_half"][phase_build],
                sigma=spatial_smooth_sigma,
                axis=1,
            )

            if np.isnan(tc_true_1st).any():
                tc_true_1st = np.nan_to_num(tc_true_1st, nan=0.0)
            if np.isnan(tc_true_2nd).any():
                tc_true_2nd = np.nan_to_num(tc_true_2nd, nan=0.0)
        else:
            raise KeyError("Please provide non-interleaved 'true_first_half' blocks.")

        baseline_label = "INTRA-TRAIN (Block Split)"
        intra_drift = get_raw_pv_corr(tc_true_1st, tc_true_2nd)

        for val in intra_drift:
            # A. True Baseline
            data_rows.append(
                {
                    "Comparison": "True Stability",
                    "Phase": baseline_label,
                    "PV Correlation (R)": val,
                }
            )
            # B. Pred Baseline (Assumed equal to true baseline drift)
            data_rows.append(
                {
                    "Comparison": "Pred Stability",
                    "Phase": baseline_label,
                    "PV Correlation (R)": val,
                }
            )

        # C. Model Fit Baseline (How well the model fits during non-remapping training)
        intra_fit = get_raw_pv_corr(
            smoothed_data["true"][phase_build], smoothed_data["pred"][phase_build]
        )
        for val in intra_fit:
            data_rows.append(
                {
                    "Comparison": "Model Fit",
                    "Phase": baseline_label,
                    "PV Correlation (R)": val,
                }
            )

        # --- 3. Compute Cross-Phase Stability and Fit ---
        ref_true = smoothed_data["true"][phase_build]
        ref_pred = smoothed_data["pred"][phase_build]

        for phase in phases:
            phase_label = phase.upper()

            # A. True vs True (Stability relative to full baseline phase)
            stab_true = get_raw_pv_corr(ref_true, smoothed_data["true"][phase])
            for val in stab_true:
                data_rows.append(
                    {
                        "Comparison": "True Stability",
                        "Phase": phase_label,
                        "PV Correlation (R)": val,
                    }
                )

            # B. Pred vs Pred (Model Prediction Stability)
            stab_pred = get_raw_pv_corr(ref_pred, smoothed_data["pred"][phase])
            for val in stab_pred:
                data_rows.append(
                    {
                        "Comparison": "Pred Stability",
                        "Phase": phase_label,
                        "PV Correlation (R)": val,
                    }
                )

            # C. Model Fit (Pred vs True within active phase)
            model_fit = get_raw_pv_corr(
                smoothed_data["true"][phase], smoothed_data["pred"][phase]
            )
            for val in model_fit:
                data_rows.append(
                    {
                        "Comparison": "Model Fit",
                        "Phase": phase_label,
                        "PV Correlation (R)": val,
                    }
                )

        df_plot = pd.DataFrame(data_rows)

        # --- 4. Plotting ---
        fig, ax = plt.subplots(figsize=(12, 10))
        palette = {
            "True Stability": "#2ca02c",
            "Pred Stability": "#9467bd",
            "Model Fit": "#ff7f0e",
        }

        sns.boxplot(
            data=df_plot,
            x="Phase",
            y="PV Correlation (R)",
            hue="Comparison",
            palette=palette,
            ax=ax,
        )
        # Superimpose Stripplot
        sns.stripplot(
            data=df_plot,
            x="Phase",
            y="PV Correlation (R)",
            hue="Comparison",
            palette=palette,
            dodge=True,
            edgecolor="black",
            linewidth=1,
            alpha=0.7,
            ax=ax,
            marker="o",
            size=10,
        )

        # --- 5. Pure Statistical Testing Against Block Control ---
        baseline_label = "INTRA-TRAIN (Block Split)"
        # --- 5. Corrected Statistical Testing Across All Categories ---
        pairs = [
            # Did biological tracking drop below normal session drift?
            ((baseline_label, "True Stability"), ("COND", "True Stability")),
            ((baseline_label, "True Stability"), ("POST", "True Stability")),
            # Did model prediction stability drop below expected drift?
            ((baseline_label, "Pred Stability"), ("COND", "Pred Stability")),
            ((baseline_label, "Pred Stability"), ("POST", "Pred Stability")),
            # Did the model's spatial fit get significantly worse during conditioning/post?
        ]

        annotator = Annotator(
            ax,
            pairs,
            data=df_plot,
            x="Phase",
            y="PV Correlation (R)",
            hue="Comparison",
        )
        annotator.configure(test="Mann-Whitney", text_format="star", loc="inside")
        annotator.apply_and_annotate()

        # --- 6. Styling ---
        ax.set_title(
            "PV Correlations Across Phases (Corrected for Block-Split Drift)",
            fontsize=14,
            pad=15,
        )
        ax.set_xlabel("Experimental Phase", fontsize=12)
        ax.set_ylabel("Population Vector Correlation (R)", fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(-0.1, 1.2)

        plt.tight_layout()

        if path is not None:
            fig.savefig(
                os.path.join(
                    path, f"pv_block_stability_stats_speed_{use_speed_filter}.png"
                ),
                dpi=300,
            )
            fig.savefig(
                os.path.join(
                    path, f"pv_block_stability_stats_speed_{use_speed_filter}.svg"
                )
            )

        plt.show()

    def plot_pv_correlation_vs_training_baseline(
        self,
        analysis_data: Dict[str, Dict[str, np.ndarray]],
        target_map: str = "true",  # Either 'true' or 'pred'
        group_by: str = "Phase",  # Can be swapped out for 'manipe', 'nameExp', etc.
        metadata: Optional[Dict[str, any]] = None,
        spatial_smooth_sigma: float = 1.5,
        path: Optional[str] = None,
    ):
        """Compares cross-phase PV stability (Training vs. Next Phases) against the

        neutral baseline representational drift (Training 1st half vs. Training 2nd half).
        """
        from statannotations.Annotator import Annotator

        from neuroencoders.utils.wrappers import get_raw_pv_corr

        if target_map not in ["true", "pred"]:
            raise ValueError("target_map must be either 'true' or 'pred'")

        phase_build = "_training"
        phases = ["cond", "post"]

        meta_dict = metadata if metadata is not None else {}
        data_rows = []

        # --- 1. Establish the Neutral Control Baseline (Intra-Training Drift) ---
        first_half_key = f"{target_map}_first_half"
        second_half_key = f"{target_map}_second_half"

        tc_train_1st = gaussian_filter1d(
            analysis_data[first_half_key][phase_build],
            sigma=spatial_smooth_sigma,
            axis=1,
        )
        tc_train_2nd = gaussian_filter1d(
            analysis_data[second_half_key][phase_build],
            sigma=spatial_smooth_sigma,
            axis=1,
        )

        # Patch NaNs to prevent computational failure
        if np.isnan(tc_train_1st).any():
            tc_train_1st = np.nan_to_num(tc_train_1st, nan=0.0)
        if np.isnan(tc_train_2nd).any():
            tc_train_2nd = np.nan_to_num(tc_train_2nd, nan=0.0)

        # Compute internal baseline drift
        baseline_label = "BASELINE (Intra-Train)"
        intra_train_corr = get_raw_pv_corr(tc_train_1st, tc_train_2nd)

        for val in intra_train_corr:
            row = {"Phase": baseline_label, "PV Correlation (R)": val}
            row.update(meta_dict)
            data_rows.append(row)

        # --- 2. Compute Cross-Phase Stability (Full Training vs. Next Phases) ---
        tc_train_full = gaussian_filter1d(
            analysis_data[target_map][phase_build], sigma=spatial_smooth_sigma, axis=1
        )
        if np.isnan(tc_train_full).any():
            tc_train_full = np.nan_to_num(tc_train_full, nan=0.0)

        for phase in phases:
            if phase not in analysis_data[target_map]:
                continue
            phase_display = phase.upper()

            tc_next_full = gaussian_filter1d(
                analysis_data[target_map][phase], sigma=spatial_smooth_sigma, axis=1
            )
            if np.isnan(tc_next_full).any():
                tc_next_full = np.nan_to_num(tc_next_full, nan=0.0)

            # Calculate cross-phase remapping relative to full training profile
            cross_corr = get_raw_pv_corr(tc_train_full, tc_next_full)

            for val in cross_corr:
                row = {"Phase": phase_display, "PV Correlation (R)": val}
                row.update(meta_dict)
                data_rows.append(row)

        df_plot = pd.DataFrame(data_rows)

        if group_by not in df_plot.columns:
            raise KeyError(
                f"Group attribute '{group_by}' missing from metadata mapping."
            )

        # --- 3. Render the Comparison Visualization ---
        fig, ax = plt.subplots(figsize=(10, 6))

        palette = {
            "true": "#2ca02c",
            "pred": "#9467bd",
            "Model Fit": "#ff7f0e",
        }

        sns.boxplot(
            data=df_plot,
            x="Phase",
            y="PV Correlation (R)",
            hue=group_by if group_by != "Phase" else None,
            palette=None,
            color=palette[target_map],
            ax=ax,
            width=0.5,
        )
        sns.stripplot(
            data=df_plot,
            x="Phase",
            y="PV Correlation (R)",
            hue=group_by if group_by != "Phase" else None,
            palette=None,
            color=palette[target_map],
            dodge=False,
            edgecolor="black",
            linewidth=1,
            alpha=0.7,
            ax=ax,
            marker="o",
            size=10,
        )

        # --- 4. Statistical Verification: Are the active phases significantly below Baseline? ---
        pairs = []
        target_phases = [
            p.upper() for p in phases if p.upper() in df_plot["Phase"].values
        ]

        for target_phase in target_phases:
            if group_by != "Phase":
                for grp in df_plot[group_by].unique():
                    pairs.append(((baseline_label, grp), (target_phase, grp)))
            else:
                pairs.append((baseline_label, target_phase))

        if len(pairs) > 0:
            try:
                annotator = Annotator(
                    ax,
                    pairs,
                    data=df_plot,
                    x="Phase",
                    y="PV Correlation (R)",
                    hue=group_by if group_by != "Phase" else None,
                )
                # Using 'less' as the alternative hypothesis explicitly checks if cross-phase R is UNDER baseline
                annotator.configure(
                    test="Mann-Whitney-Greater-Lower", text_format="star", loc="inside"
                )
                # Note: If your statannotations version expects standard 'Mann-Whitney', swap back to it
                # and it will run a two-sided test.
                annotator.apply_and_annotate()
            except Exception as e:
                # Fallback for older statannotations setups
                try:
                    annotator.configure(
                        test="Mann-Whitney", text_format="star", loc="inside"
                    )
                    annotator.apply_and_annotate()
                except Exception:
                    print(f"Skipping annotations: {e}")

        # --- 5. Custom Styling & File Save Handling ---
        ax.set_title(
            f"Loss of Population Vector correlation vs. Training ({target_map.upper()})",
            fontsize=13,
            pad=15,
        )
        ax.set_xlabel("Experimental Target Phase Block", fontsize=11)
        ax.set_ylabel("Population Vector Correlation (R)", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(-0.1, 1.2)

        plt.tight_layout()

        if path is not None:
            fn = f"cross_phase_vs_baseline_{target_map}_by_{group_by}"
            fig.savefig(os.path.join(path, f"{fn}.png"), dpi=300)
            fig.savefig(os.path.join(path, f"{fn}.svg"))

        plt.show()


def _compute_tuning_curves_for_result(
    results_obj: "Mouse_Results",
    suffix: Optional[str] = None,
    feature_name: str = "linearTrue",
    idWindow: int = 0,
    use_speed_filter: bool = True,
    count_thresh: Optional[int] = None,
    keep_id_neurons: Optional[np.ndarray] = None,
    bin_size: float = 0.05,
    mode: str = "closest",
    **kwargs,
):
    """Shared tuning-curve computation using non-interleaved half-splitting."""

    n_dims = kwargs.get("n_dims", 2)
    normalize = kwargs.get("normalize", "linear" in feature_name)
    half = kwargs.get("half", None)

    if suffix is not None:
        if "_" in suffix:
            phase = suffix.strip("_")
        else:
            phase = suffix
            suffix = "_" + suffix
    else:
        suffix = None
        phase = None

    data_helper = getattr(results_obj, "data_helper", None) or getattr(
        results_obj, "DataHelper", None
    )
    if kwargs.get("data_helper", None) is not None:
        data_helper = kwargs["data_helper"]
    if data_helper is None:
        raise ValueError("Results object does not expose a data helper.")

    if suffix is not None:
        feature = results_obj.resultsNN_phase[suffix].get(feature_name)[idWindow]
        time = results_obj.resultsNN_phase[suffix]["times"][idWindow].flatten()
        speedMask = results_obj.resultsNN_phase[suffix]["speedMask"][idWindow].flatten()
        posIndex = results_obj.resultsNN_phase[suffix]["posIndex"][idWindow].flatten()
        speeds = results_obj.DataHelper.fullBehavior["Speed"].flatten()
        base_posIndex = np.arange(
            results_obj.DataHelper.fullBehavior["Positions"].shape[0]
        )
        if base_posIndex.shape[0] == speeds.shape[0] + 1:
            speeds = np.concatenate((speeds, [speeds[-1]]))
        speeds = speeds[posIndex]
    else:
        feature = results_obj.DataHelper.fullBehavior["Positions"][:, :2]
        if "linear" in feature_name:
            feature = results_obj.l_function(feature)[1]
        time = results_obj.DataHelper.fullBehavior["positionTime"].flatten()
        speedMask = results_obj.DataHelper.fullBehavior["Times"][
            "speedFilter"
        ].flatten()
        speeds = results_obj.DataHelper.fullBehavior["Speed"]
        if time.shape[0] == speeds.shape[0] + 1:
            time = time[1:]
        if feature.shape[0] == speeds.shape[0] + 1:
            feature = feature[1:]

    try:
        spike_data = data_helper.get_spike_data()
    except FileNotFoundError:
        spike_data = data_helper.get_spike_data(folder=results_obj.network_path)

    if kwargs.get("use_pc_only", False):
        neuron_classif = data_helper.get_neuron_classifications()
        pc_mask = ["PC" in neur for neur in neuron_classif]
        spike_data = spike_data[pc_mask]

    speed_tsd = TsdFrame(t=time, d=speeds.flatten())
    speed_df = speed_tsd.as_dataframe()
    rolling_median = speed_df.rolling(window=5, center=True, min_periods=1).median()
    smoothed_speed = Tsd(
        rolling_median.index.values,
        rolling_median.values.flatten(),
        time_support=speed_tsd.time_support,
    )
    above_speed_epoch = (
        smoothed_speed.threshold(3, "aboveequal")
        .time_support.merge_close_intervals(0.2)
        .drop_short_intervals(1)
    )
    not_nan_epoch = (
        Tsd(
            t=data_helper.fullBehavior["positionTime"].flatten(),
            d=np.isnan(data_helper.fullBehavior["Positions"]).any(axis=1).flatten(),
        )
        .threshold(0.5, "below")
        .time_support
    )

    data_to_use = spike_data.restrict(Ts(t=time).time_support).count(bin_size)
    features = (
        Tsd(t=time, d=feature)
        if len(feature.shape) == 1
        else TsdFrame(t=time, d=feature[:, :n_dims])
    )

    epochs_to_use = (
        not_nan_epoch.intersect(above_speed_epoch)
        if use_speed_filter
        else not_nan_epoch
    )

    bin_edges = kwargs.pop("nb_bins", 50 if len(feature.shape) == 1 else 30)
    range_feature = kwargs.pop(
        "feat_range", (0, 1) if len(feature.shape) == 1 else [(0, 1), (0, 1)]
    )
    feature_names = kwargs.pop(
        "feature_names", [feature_name] if len(feature.shape) == 1 else ["x", "y"]
    )

    if kwargs.get("epoch", None) is not None:
        my_epoch = kwargs.get("epoch")
        epochs_to_use = epochs_to_use.intersect(my_epoch)

    if half is not None:
        median_time = np.median(time)
        if half == "first":
            is_half = time <= median_time
        elif half == "second":
            is_half = time > median_time
        elif half == "odd" or half == "even":
            posIndex = results_obj.resultsNN_phase[suffix]["posIndex"][
                idWindow
            ].flatten()
            if half == "odd":
                is_half = posIndex % 2 != 0
            elif half == "even":
                is_half = posIndex % 2 == 0
        else:
            raise ValueError(f"Invalid value for 'half': {half}.")

        epochs_half = Tsd(t=time, d=is_half).threshold(1, "aboveequal").time_support
        epochs_to_use = epochs_to_use.intersect(epochs_half)

    tuning_curves = compute_tuning_curves(
        data=data_to_use,
        features=features,
        bins=bin_edges,
        epochs=epochs_to_use,
        range=range_feature,
        feature_names=feature_names,
        return_counts=False,
        mode=mode,
    )
    tuning_curves = tuning_curves.copy()

    sigma = kwargs.pop("sigma", None)
    if sigma is None:
        if len(features.values.shape) == 1 or features.values.shape[1] == 1:
            sigma = (0, 2)
            tuning_curves.values = gaussian_filter_nan(
                tuning_curves.values, sigma=sigma
            )
        elif features.values.shape[1] == 2:
            sigma = (0, 1, 1)
            allowed_mask = results_obj.get_allowed_mask_for_bin_size(
                tuning_curves.values.shape[1], tuning_curves.values.shape[2]
            ).T
            smoothed = np.empty_like(tuning_curves.values)
            iterations = kwargs.get("iterations", 5)
            for i in range(tuning_curves.values.shape[0]):
                smoothed[i] = topological_smooth(
                    tuning_curves.values[i], allowed_mask, iterations=iterations
                )
            tuning_curves.values = smoothed
        else:
            sigma = 1
            tuning_curves.values = gaussian_filter_nan(
                tuning_curves.values, sigma=sigma
            )

    id_neurons = np.array(list(spike_data.keys()))

    # -------------------------------------------------------------
    # TEMPLATE MASKING LOGIC
    # -------------------------------------------------------------
    if keep_id_neurons is not None:
        mask = np.isin(id_neurons, keep_id_neurons)
        tuning_curves = tuning_curves[mask]
        id_neurons = id_neurons[mask]

    elif count_thresh is not None:
        under_thresh = (
            np.nansum(
                tuning_curves.counts,
                axis=1 if len(features.values.shape) == 1 else (1, 2),
            )
            < count_thresh
        )
        tuning_curves = tuning_curves[~under_thresh]
        id_neurons = id_neurons[~under_thresh]

    if normalize:
        try:
            tuning_curves.values = results_obj.normalize_tuning_curves(
                tuning_curves.values,
                method=kwargs.get("scaling_method", "minmax"),
                return_cmap=kwargs.get("return_cmap", False),
            )
        except ValueError:
            tuning_curves.values = np.ones_like(tuning_curves.values) * np.nan

    extracted_fields = {}
    if len(features.values.shape) == 2:
        for pos_idx, py_id in enumerate(id_neurons):
            rate_map = tuning_curves.values[pos_idx]
            fields = extract_place_fields(rate_map, threshold_ratio=0.2)
            extracted_fields[py_id] = fields
    else:
        extracted_fields = None

    return tuning_curves, id_neurons, spike_data, phase, extracted_fields


def clean_map(rate_map, threshold_ratio=0.2, min_field_size=5, max_iters=50):
    """
    Replicates MATLAB's recursive CleanMap function.
    Finds the global peak; if its associated field is smaller than min_field_size,
    it zeroes out that tiny field and tries again.
    """
    from scipy.ndimage import label

    rate = rate_map.copy()

    for _ in range(max_iters):
        peak_val = np.nanmax(rate)
        if peak_val <= 0 or np.isnan(peak_val):
            break

        peak_idx = np.unravel_index(np.nanargmax(rate), rate.shape)

        # Find the field associated with this peak
        binary_mask = rate > (threshold_ratio * peak_val)
        labeled_array, _ = label(binary_mask)
        peak_label = labeled_array[peak_idx]

        if peak_label == 0:
            break

        field_mask = labeled_array == peak_label
        field_size = np.sum(field_mask)

        # If the peak belongs to a tiny field, delete it and repeat
        if 0 < field_size < min_field_size:
            rate[field_mask] = 0
        else:
            # The peak field is large enough, stop cleaning
            break

    return rate


def extract_place_fields(rate_map, threshold_ratio=0.5, min_field_size=5):
    """
    Replicates MATLAB's FindAllPlaceFields logic for extracting discrete
    firing fields from a 2D rate map using connected components, including CleanMap.
    """
    from scipy.ndimage import label

    if np.nanmax(rate_map) <= 0 or np.all(np.isnan(rate_map)):
        return [np.zeros_like(rate_map, dtype=bool)]

    rate = rate_map.copy()
    rate[np.isnan(rate)] = 0

    # 1. Clean the map first, exactly like MATLAB
    rate = clean_map(rate, threshold_ratio, min_field_size)

    fields = []
    field_sizes = []

    # 2. Find up to 2 candidate fields
    for i in range(2):
        peak_val = np.max(rate)
        if peak_val <= 0:
            break

        # MATLAB's FindPeakLocation equivalent
        peak_idx = np.unravel_index(np.argmax(rate), rate.shape)

        # MATLAB's FindFiringField equivalent
        thresh = threshold_ratio * peak_val
        binary_mask = rate > thresh

        labeled_array, num_features = label(binary_mask)
        peak_label = labeled_array[peak_idx]

        if peak_label == 0:
            break

        field_mask = labeled_array == peak_label
        f_size = np.sum(field_mask)

        fields.append(field_mask)
        field_sizes.append(f_size)

        # Remove this firing field from the rate map for next iteration
        rate[field_mask] = 0

    if len(fields) == 0:
        return [np.zeros_like(rate_map, dtype=bool)]

    # 3. Choose between the two candidate fields
    if len(fields) == 1 or field_sizes[1] == 0:
        return [fields[0]]

    size_relative_difference = field_sizes[1] / field_sizes[0]

    if size_relative_difference > 3.0:
        return [fields[1]]
    elif size_relative_difference < 0.33:
        return [fields[0]]
    else:
        return fields  # Returns both fields


def smooth_signal(signal, N):
    """
    Simple smoothing by convolving a filter with 1/N.

    Parameters
    ----------
    signal : array_like
        Signal to be smoothed
    N : int
        smoothing_factor

    Returns
    -------
    signal : array_like
            Smoothed signal
    """
    if N is True:
        N = 10
    # Preprocess edges
    signal = np.concatenate([signal[0:N], signal, signal[-N:]])
    # Convolve
    signal = np.convolve(signal, np.ones((N,)) / N, mode="same")
    # Postprocess edges
    signal = signal[N:-N]

    return signal


def gaussian_filter_nan(a, sigma, mode="nearest", cval=0.0):
    """
    Smoothes a 1D or ND array ignoring NaNs using normalized convolution.

    Parameters:
        a (array_like): Input array to smooth.
        sigma (scalar or sequence): Standard deviation for Gaussian kernel.
        mode (str): Strategy for handling boundaries ('nearest', 'reflect', 'wrap').
                    Use 'wrap' for circular tuning curves (e.g., orientation/direction).
    """
    from scipy.ndimage import gaussian_filter

    a = np.asarray(a)
    nan_mask = np.isnan(a)

    # Replace NaNs with 0 in-place on a copy to save memory/time
    v = np.where(nan_mask, 0.0, a)

    # Calculate the denominator (the smoothed validity mask)
    w = gaussian_filter((~nan_mask).astype(float), sigma=sigma, mode=mode, cval=cval)

    # Calculate the numerator
    v_smoothed = gaussian_filter(v, sigma=sigma, mode=mode, cval=cval)

    # Avoid Divide-by-Zero warnings; where w == 0, result becomes NaN
    return np.divide(v_smoothed, w, out=np.full_like(a, np.nan), where=w > 0)


def convert_spectrum_in_frequencies(f, t, data_spectro, **kwargs):
    """
    Convert spectrogram data into dominant frequencies and power over time.

    Parameters:
    -----------
    f : array-like
        Frequency axis vector.
    t : array-like
        Time axis vector (e.g., in 1e-4s).
    data_spectro : 2D array-like
        Spectrogram data matrix of shape (time_bins, frequency_bins).
    **kwargs:
        bin_size (int): Size of the binning window. Default is 1.
        frequency_band (list/tuple): [min_freq, max_freq]. Default is [1, 8].
        smooth_fact (int): Window size for smoothing the frequency output.

    Returns:
    --------
    spectrum_frequency : pynapple.Tsd
        Time series of the dominant frequencies.
    power_tsd : pynapple.Tsd
        Time series of the power at those peak frequencies.
    """
    # 1. Handle optional arguments (varargin equivalent)
    bin_size = kwargs.get("bin_size", 1)
    frequency_band = kwargs.get("frequency_band", [1, 8])
    smooth_fact = kwargs.get("smooth_fact", None)

    f = np.asarray(f)
    t = np.asarray(t)
    data_spectro = np.asarray(data_spectro)

    # 2. Find closest indices for the frequency band
    f_diff_median = np.median(np.diff(f))

    # MATLAB: find(f > band - median & f < band + median)
    f1_indices = np.where(
        (f > frequency_band[0] - f_diff_median)
        & (f < frequency_band[0] + f_diff_median)
    )[0]
    f2_indices = np.where(
        (f > frequency_band[1] - f_diff_median)
        & (f < frequency_band[1] + f_diff_median)
    )[0]

    if len(f1_indices) == 0 or len(f2_indices) == 0:
        raise ValueError(
            "Frequency band bounds could not be matched with the frequency vector."
        )

    f1 = np.min(f1_indices)
    f2 = np.min(f2_indices)

    # 3. Extract peak power and peak frequency indices
    if bin_size == 1:
        # Slice data for the frequency band
        spectro_slice = data_spectro[
            :, f1 : f2 + 1
        ]  # +1 to include f2 in Python slicing

        # Max along the frequency axis (axis=1)
        power = np.max(spectro_slice, axis=1)
        spectrum_peak = np.argmax(spectro_slice, axis=1)
        time_vector = t
    else:
        num_bins = int(np.ceil(len(t) / bin_size)) - 1
        power = np.zeros(num_bins)
        spectrum_peak = np.zeros(num_bins, dtype=int)
        time_vector = np.zeros(num_bins)

        for i in range(num_bins):
            # MATLAB: (i-1)*bin_size+1:i*bin_size -> Python slicing: i*bin_size : (i+1)*bin_size
            start_idx = i * bin_size
            end_idx = (i + 1) * bin_size

            # Equivalent to MATLAB nanmean(Data_Spectro(..., F1:F2))
            mean_spectro_window = np.nanmean(
                data_spectro[start_idx:end_idx, f1 : f2 + 1], axis=0
            )

            power[i] = np.max(mean_spectro_window)
            spectrum_peak[i] = np.argmax(mean_spectro_window)

            # Mean time for the bin
            time_vector[i] = np.nanmean([t[start_idx], t[end_idx - 1]])

    # 4. Map indices back to actual frequencies and handle noise/boundaries
    frequencies_with_noise = f[spectrum_peak + f1]

    # Set values exactly equal to the lower bound frequency to NaN
    frequencies_with_noise = np.where(
        frequencies_with_noise == f[f1], np.nan, frequencies_with_noise
    )

    # 5. Apply Smoothing (Equivalent to runmean_BM)
    if smooth_fact is not None:
        # Using pandas rolling mean to mimic running mean with NaN handling
        frequencies_with_noise = (
            pd.Series(frequencies_with_noise)
            .rolling(window=smooth_fact, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )

    # 6. Assign NaNs to power where frequency is NaN
    power = np.where(np.isnan(frequencies_with_noise), np.nan, power)

    # 7. Convert to pynapple Time Series Data (tsd) objects
    spectrum_frequency = Tsd(t=time_vector, d=frequencies_with_noise)
    power_tsd = Tsd(t=time_vector, d=power)

    return spectrum_frequency, power_tsd


def compute_gap_protected_peth(
    sess_times, pred_loss, rip_times, window_size, valid_epochs=None
):
    """Computes a gap-protected Peri-Event Time Histogram using a single, globally aligned grid."""
    import numpy as np

    if len(sess_times) < 2 or len(rip_times) == 0:
        return None

    if isinstance(window_size, (tuple, list)):
        win_min, win_max = window_size
    else:
        win_min, win_max = -window_size, window_size

    # 1. Compute a robust GLOBAL dt (ignoring massive inter-session gaps > 1 second)
    dts = np.diff(sess_times)
    median_dt = np.nanmedian(dts[dts < 1.0])

    if np.isnan(median_dt) or median_dt <= 0:
        return None

    max_allowed_gap = median_dt * 2.0

    # 2. Build one massive, perfectly regular time grid from start to finish (Takes ~2 MB)
    reg_time = np.arange(sess_times[0], sess_times[-1], median_dt)

    # 3. Interpolate
    reg_data = np.interp(reg_time, sess_times, pred_loss)

    # 4. Gap Protection: Natively fills the massive inter-session voids with NaNs
    idx = np.searchsorted(sess_times, reg_time)
    idx = np.clip(idx, 1, len(sess_times) - 1)

    left_dist = np.abs(reg_time - sess_times[idx - 1])
    right_dist = np.abs(reg_time - sess_times[idx])
    min_dist = np.minimum(left_dist, right_dist)

    reg_data[min_dist > max_allowed_gap] = np.nan

    # 5. Wrap in Tsd WITHOUT passing time_support (Keeps it 100% regular for Pynapple)
    loss_tsd_final = Tsd(t=reg_time, d=reg_data)

    # 6. Restrict the RIPPLES to valid epochs (so we don't analyze home-cage ripples)
    rip_ts = Ts(t=rip_times)
    if valid_epochs is not None:
        rip_ts = rip_ts.restrict(valid_epochs)

    if len(rip_ts) == 0:
        return None

    # 7. Compute PETH exactly once (Guarantees perfect bin alignment)
    peth = compute_perievent(
        data=loss_tsd_final,
        events=rip_ts,
        window=(win_min, win_max),
        epochs=valid_epochs,
    )

    return peth


def topological_smooth(data, mask, iterations=5):
    """
    Smooths a 2D array by diffusing mass only through valid neighboring pixels.
    Acts as a geometry-aware alternative to Gaussian blurring.

    data: 2D numpy array (e.g., your histogram)
    mask: 2D boolean array (True for valid maze space, False for forbidden)
    iterations: Higher = wider smoothing radius (approx sigma = sqrt(iterations))
    """
    # Ensure data starts with NaNs in the forbidden zones
    smoothed = data.copy()
    smoothed[~mask] = np.nan

    for _ in range(iterations):
        # Shift the matrix to grab nearest neighbors
        # (padding with NaNs to prevent wrapping around the edges)
        up = np.pad(smoothed, ((1, 0), (0, 0)), constant_values=np.nan)[:-1, :]
        down = np.pad(smoothed, ((0, 1), (0, 0)), constant_values=np.nan)[1:, :]
        left = np.pad(smoothed, ((0, 0), (1, 0)), constant_values=np.nan)[:, :-1]
        right = np.pad(smoothed, ((0, 0), (0, 1)), constant_values=np.nan)[:, 1:]

        # Stack the center and its 4 neighbors
        neighbors = np.stack([smoothed, up, down, left, right])

        # nanmean automatically ignores NaN walls and edge boundaries,
        # mathematically preventing mass from jumping across forbidden zones
        new_smoothed = np.nanmean(neighbors, axis=0)

        # Re-enforce the absolute boundary
        new_smoothed[~mask] = np.nan
        smoothed = new_smoothed

    return smoothed
