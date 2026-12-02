"""
Neuroencoders: LSTMandSpikeNetwork
an_network module for training and managing LSTM and spiking neural networks.
"""
# Pierre 14/02/21:
# Reorganization of the code:
# One class for the network
# One function for the training boom nahui
# We save the model every epoch during the training
# Dima 21/01/22:
# Cleanining and rewriting of the module

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Only show errors, not warnings
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# Get common libraries
import dill as pickle
import h5py
import hdf5plugin
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import wandb
from keras import ops as kops
from tqdm import tqdm
from wandb.integration.keras import WandbMetricsLogger

from neuroencoders.fullEncoder import nnUtils
from neuroencoders.fullEncoder.nnUtils import (
    AnatomicalEmbedding,
    ContrastiveMonitor,
    ContrastiveRegressionLoss,
    ContrastiveVisualizer,
    ContrastiveWeightsMonitor,
    CyclicMAE,
    EarlyStoppingByLossVal,
    GaussianHeatmapLayer,
    GaussianHeatmapLosses,
    GroupAttentionFusion,
    KLAnnealingCallback,
    LearnableTemperature,
    MaskedGlobalAveragePooling1D,
    MaskedSequential,
    MaskingLayer,
    MemoryUsageCallbackExtended,
    MultiTokenSpatialDensityHead,
    NeuralDataAugmentation,
    OrdinalPositionalEncoding,
    PlotContrastiveWeightsCallback,
    PositionError2D,
    PositionalEncoding,
    ScaledSigmoid,
    SpikeEncoder,
    SpikeNet1D,
    SpikeNet2D,
    SpikeSequenceProcessor,
    SpikeTokenDropout,
    TransformerEncoderBlock,
    TransformerIdentityAuditCallback,
    UMazeProjectionLayer,
    UnMaskingLayer,
    UnsupervisedReconstructionLoss,
    VQReconstructionCallback,
    VQVisualizerCallback,
    WandBErrorMapCallback,
)
from neuroencoders.importData.epochs_management import get_epochs_mask, inEpochsMask

# Get utility functions
from neuroencoders.importData.rawdata_parser import get_stride_from_args
from neuroencoders.utils.global_classes import (
    DEFAULT_GRIDSIZE,
    DataHelper,
    Params,
    Project,
    SpatialConstraintsMixin,
)


# We generate a model with the functional Model interface in tensorflow
########### START OF FULL NETWORK CLASS #####################
class LSTMandSpikeNetwork(SpatialConstraintsMixin):
    """
    LSTMandSpikeNetwork class, the main ann Class.

    Parameters
    ----------
    projectPath : Project object
        Contains the path to the project, the xml file, the dat file, the positions...

    params : Params object
        Contains the parameters of the network (nb of Groups, nb of channels per group, nb of features...)

    deviceName : str, optional, default to CPU
    debug : bool, optional, default to False (whether to use tf profiler with tensorboard)
    phase : str, optional, default to None (if the nnBehavior is used in for a specific session (pre, post...))

    **kwargs : dict, optional
        Additional parameters for the network, such as Transformer vs LSTM, dropout rates, learning rates, activation functions, etc.
    """

    def __init__(
        self,
        projectPath: Project,
        params: Params,
        deviceName: str = "/device:CPU:0",
        debug: bool = False,
        phase: Optional[str] = None,
        **kwargs,
    ):
        # Initialize SpatialConstraintsMixin
        grid_size = getattr(params, "GaussianGridSize", DEFAULT_GRIDSIZE)

        # Moved the initialization of the DataHelper here
        if kwargs.get("linearizer", None) is not None:
            self.Linearizer = kwargs["linearizer"]
            self.fix_linearizer(self.Linearizer.mazePoints, self.Linearizer.tsProj)
            self.maze_params = self.Linearizer.maze_params
        else:
            self.maze_points = None
            self.ts_proj = None
            self.mazePoints_tensor = None
            self.tsProjTensor = None
            self.maze_params = None

        super(LSTMandSpikeNetwork, self).__init__(
            grid_size=grid_size,
            maze_params=self.maze_params,
            device=deviceName,
            **kwargs,
        )

        self.clear_session()
        ### Main parameters here
        self.projectPath = projectPath  # Project object containing the path to the project, the xml file, the dat file, the positions...
        self.params = params  # Params object containing the parameters of the network (nb of Groups, nb of channels per group, nb of features...)
        self.deviceName = deviceName
        self.debug = debug
        self.target = params.target
        self.phase = phase
        self.suffix = "_" + str(phase) if phase is not None else ""
        self._setup_folders()
        self._setup_feature_description()
        self.preprocess_normalization = kwargs.get(
            "normalize_in_pipeline",
            getattr(self.params, "normalize_in_pipeline", False),
        )
        self.normalization_stats = None
        self.learnable_contrastive_temperature = kwargs.get(
            "learnable_contrastive_temperature",
            getattr(self.params, "learnable_contrastive_temperature", False),
        )
        self.contrastive_temperature_layer = None

        self.max_nb_spikes = kwargs.get(
            "max_nb_spikes", None
        )  # maximum number of spikes per group to consider in the window, for batching purposes
        if self.max_nb_spikes is None:
            raise ValueError(
                "max_nb_spikes must be provided in kwargs or set in params for batching purposes."
            )

        self.max_spikes_per_group = kwargs.get("max_spikes_per_group", None)
        if self.max_spikes_per_group is None:
            self.max_spikes_per_group = int(self.max_nb_spikes / self.params.nGroups)

        print("")
        if self.params.usingMixedPrecision:
            print(f"Using mixed precision with float16 on device {self.deviceName}")
            policy = tf.keras.mixed_precision.Policy("mixed_bfloat16")
            tf.keras.mixed_precision.set_global_policy(policy)
            print("Compute dtype:", policy.compute_dtype)
            print("Variable dtype:", policy.variable_dtype)
        else:
            tf.keras.mixed_precision.set_global_policy("float32")
            print(
                f"Not using mixed precision, using float32 on device {self.deviceName}"
            )

        self._parse_target_structure()

        self.zeroForGather = tf.zeros([1, self.params.nFeatures])
        if params.denseweight:
            if kwargs.get("behaviorData", None) is None:
                warnings.warn(
                    '"behaviorData" not provided, using default setup WITHOUT Dense Weight. Is your code version deprecated?'
                )
            else:
                self.setup_dynamic_dense_loss(**kwargs)
        else:
            self.setup_training_data(**kwargs)
            # just for sake of compatibility

        if (
            getattr(params, "GaussianHeatmap", False)
            or getattr(params, "OversamplingResampling", False)
            or getattr(params, "contrastive_loss", False)
        ):
            assert not params.denseweight, (
                "Cannot use both GaussianHeatmap and DenseWeight"
            )
            if kwargs.get("behaviorData", None) is None:
                warnings.warn(
                    '"behaviorData" not provided, using default setup WITHOUT Gaussian Heatmap layering. Is your code version deprecated?'
                )
            else:
                self.lfunction_layer_params = {
                    "maze_points": self.maze_points,
                    "ts_proj": self.ts_proj,
                    "device": self.deviceName,
                }
                self.setup_gaussian_heatmap(**kwargs)
        else:
            self.gaussian_heatmap_params = None
            self.lfunction_layer_params = None

        self._build_model(**kwargs)

    def set_input_normalization_mode(self, enabled: bool):
        """Enable or disable the spike-net input normalization layers."""
        for spike_net in getattr(self, "spikeNets", []):
            spike_net.apply_input_normalization = enabled

    def _setup_folders(self):
        self.folderResult = self.projectPath.folderResult
        try:
            self.folderResultSleep = self.projectPath.folderResultSleep
        except AttributeError:
            self.folderResultSleep = os.path.join(
                self.projectPath.experimentPath, "results_Sleep"
            )
            self.projectPath.folderResultSleep = self.folderResultSleep
        self.folderModels = os.path.join(self.projectPath.experimentPath, "models")
        os.makedirs(self.folderResult, exist_ok=True)
        os.makedirs(self.folderResultSleep, exist_ok=True)
        os.makedirs(self.folderModels, exist_ok=True)

    def _setup_feature_description(self):
        # The featDesc is used by the tf.io.parse_example to parse what we previously saved
        # as tf.train.Feature in the proto format.
        self.featDesc = {
            # index of the position in the position array
            "pos_index": tf.io.FixedLenFeature([], tf.int64),
            # target position: current value of the environmental correlate
            "pos": tf.io.FixedLenFeature([2], tf.float32),
            # number of spike sequence gathered in the window
            "length": tf.io.FixedLenFeature([], tf.int64),
            # the index of the groups having spike sequences in the window
            "groups": tf.io.VarLenFeature(tf.int64),
            # the mean time-steps of each spike measured in the various groups.
            # Question: should the time not be a VarLenFeature??
            "time": tf.io.FixedLenFeature([], tf.float32),
            # the exact time step from behaviorData["Times"]
            "time_behavior": tf.io.FixedLenFeature([], tf.float32),
            # sample of the spike
            "indexInDat": tf.io.VarLenFeature(tf.int64),
        }
        for g in range(self.params.nGroups):
            # the voltage values (discretized over 32 time bins) of each channel (4 most of the time)
            # of each spike of a given group in the window
            self.featDesc.update(
                {"group" + str(g): tf.io.VarLenFeature(tf.float32)}
            )  # of length nSpikes * nChannels * 32

        # Loss obtained during training
        self.trainLosses = {}

    def _parse_target_structure(self):
        """
        Parses the target string from self.params.target and returns a dictionary
        mapping output names to their dimensions, slices, and ideal activation.
        This is based on the logic in DataHelper.get_true_target().
        """
        target = self.params.target.lower()
        use_heatmap = getattr(self.params, "GaussianHeatmap", False)

        # Pre-configure the scalable activation for serialization stability
        scaled_sigmoid_activation = ScaledSigmoid(
            high=getattr(self.params, "high_rad", 2 * np.pi)
        )

        # Pos 2D dimensions: 2 for raw regression or grid size for heatmap
        pos_dim_out = 2
        if use_heatmap:
            pos_dim_out = (
                self.params.GaussianGridSize[0] * self.params.GaussianGridSize[1]
            )

        # Define structure based on the concatenation order in DataHelper.get_true_target
        structure = {}

        # dummy structure for the output of the transformer.
        structure["latent_output_pooled"] = {
            "dim": self.params.sequence_output_dim,  # independant on whats predicted,
            "slice": (0, 1),
            "activation": "linear",
        }

        # for dev only if we want to look at full sequence
        # structure["latent_output_sequence"] = {
        #     "dim": self.params.sequence_output_dim,  # actual shape is (max_nb_spikes, sequence output dim)
        #     "slice": (0, 1),
        #     "activation": "linear",
        # }

        if target == "pos":
            structure["pos_2d"] = {
                "dim": pos_dim_out,
                "slice": (0, 2),
                "activation": "sigmoid"
                if not use_heatmap
                else self.params.featureActivation,
            }
        elif target in ["lin", "linear"]:
            structure["pos_lin"] = {
                "dim": 1,
                "slice": (0, 1),
                "activation": "relu",
            }
        elif target == "linandthigmo":
            structure["pos_lin"] = {
                "dim": 1,
                "slice": (0, 1),
                "activation": "relu",
            }
            structure["thigmo"] = {
                "dim": 1,
                "slice": (1, 2),
                "activation": "sigmoid",
            }
        elif target == "linanddirection":
            structure["pos_lin"] = {
                "dim": 1,
                "slice": (0, 1),
                "activation": "relu",
            }
            structure["direction"] = {
                "dim": 1,
                "slice": (1, 2),
                "activation": "sigmoid",
            }
        elif target == "direction":
            structure["direction"] = {
                "dim": 1,
                "slice": (0, 1),
                "activation": "sigmoid",
            }
        elif target == "linandheaddirection":
            structure["pos_lin"] = {
                "dim": 1,
                "slice": (0, 1),
                "activation": "relu",
            }
            structure["hd"] = {
                "dim": 1,
                "slice": (1, 2),
                "activation": scaled_sigmoid_activation,
            }
        elif target == "linandspeed":
            structure["pos_lin"] = {
                "dim": 1,
                "slice": (0, 1),
                "activation": "relu",
            }
            structure["speed"] = {
                "dim": 1,
                "slice": (1, 2),
                "activation": "relu",
            }
        elif target == "posanddirection":
            structure["pos_2d"] = {
                "dim": pos_dim_out,
                "slice": (0, 2),
                "activation": "sigmoid"
                if not use_heatmap
                else self.params.featureActivation,
            }
            structure["direction"] = {
                "dim": 1,
                "slice": (2, 3),
                "activation": "sigmoid",
            }
        elif target == "posandheaddirection":
            structure["pos_2d"] = {
                "dim": pos_dim_out,
                "slice": (0, 2),
                "activation": "sigmoid"
                if not use_heatmap
                else self.params.featureActivation,
            }
            structure["hd"] = {
                "dim": 1,
                "slice": (2, 3),
                "activation": scaled_sigmoid_activation,
            }
        elif target == "posandspeed":
            structure["pos_2d"] = {
                "dim": pos_dim_out,
                "slice": (0, 2),
                "activation": "sigmoid"
                if not use_heatmap
                else self.params.featureActivation,
            }
            structure["speed"] = {
                "dim": 1,
                "slice": (2, 3),
                "activation": "relu",
            }
        elif target == "posanddirectionandthigmo":
            structure["pos_2d"] = {
                "dim": pos_dim_out,
                "slice": (0, 2),
                "activation": "sigmoid"
                if not use_heatmap
                else self.params.featureActivation,
            }
            structure["direction"] = {
                "dim": 1,
                "slice": (2, 3),
                "activation": "sigmoid",
            }
            structure["thigmo"] = {
                "dim": 1,
                "slice": (3, 4),
                "activation": "sigmoid",
            }
        elif target == "posandheaddirectionandspeed":
            structure["pos_2d"] = {
                "dim": pos_dim_out,
                "slice": (0, 2),
                "activation": "sigmoid"
                if not use_heatmap
                else self.params.featureActivation,
            }
            structure["hd"] = {
                "dim": 1,
                "slice": (2, 3),
                "activation": scaled_sigmoid_activation,
            }
            structure["speed"] = {
                "dim": 1,
                "slice": (3, 4),
                "activation": "relu",
            }
        elif target == "posandheaddirectionandthigmo":
            structure["pos_2d"] = {
                "dim": pos_dim_out,
                "slice": (0, 2),
                "activation": "sigmoid"
                if not use_heatmap
                else self.params.featureActivation,
            }
            structure["hd"] = {
                "dim": 1,
                "slice": (2, 3),
                "activation": scaled_sigmoid_activation,
            }
            structure["thigmo"] = {
                "dim": 1,
                "slice": (3, 4),
                "activation": "sigmoid",
            }
        else:
            # Fallback for complex unknown target
            structure["main_pred"] = {
                "dim": self.params.dimOutput,
                "slice": (0, self.params.dimOutput),
                "activation": self.params.featureActivation,
            }

        if getattr(self.params, "contrastive_loss", False):
            # Logic to aggregate all coordinates for the Contrastive Head
            # We want to find the full range of indices used by the "true" behavioral data
            all_slices = [s["slice"] for s in structure.values()]
            if all_slices:
                start_idx = min(s[0] for s in all_slices)
                end_idx = max(s[1] for s in all_slices)
                dim = getattr(self.params, "contrastive_dim", 128)

                # This slice covers everything: Pos, HD, Speed, Thigmo
                structure["latent_contrastive"] = {
                    "dim": dim,
                    "slice": (start_idx, end_idx),
                    "activation": "linear",
                }

        self.target_structure = structure

    def _parse_loss_and_metrics_dict(self, **loss_kwargs):
        loss_dict = {}
        loss_weights = {}
        metrics_dict = {}
        if not hasattr(self.params, "batch_size") and hasattr(self.params, "batchSize"):
            self.params.batch_size = self.params.batchSize

        size = loss_kwargs.pop("batch_size", self.params.batch_size)

        for name in self.outNames:
            if name == "pos_2d":
                if getattr(self.params, "GaussianHeatmap", False):
                    assert self.gaussian_heatmap_params is not None, (
                        "Gaussian heatmap parameters not set up"
                    )
                    gaussian_loss_layer_config = self.GaussianHeatmap.get_config()
                    # Setup config for GaussianHeatmapLosses
                    gaussian_loss_layer_config.update(
                        {
                            "l_function_layer_params": self.lfunction_layer_params,
                            "loss_type": getattr(self.params, "loss_type", "safe_kl"),
                            "maze_params": self.maze_params,
                            "device": self.deviceName,
                        }
                    )
                    gaussian_loss_layer_config.pop(
                        "name", None
                    )  # avoid 'name' conflict
                    gaussian_loss_layer_config.pop("trainable", None)
                    gaussian_loss_layer_config.pop("dtype", None)

                    loss_dict[name] = GaussianHeatmapLosses(
                        **gaussian_loss_layer_config,
                        **loss_kwargs,
                    )
                    self.gaussian_layer_loss_config = gaussian_loss_layer_config
                    loss_weights[name] = getattr(self.params, "heatmap_weight", 2)
                    metrics_dict[name] = [
                        PositionError2D(
                            self.GaussianHeatmap.get_config(),
                            name="dist_2d",
                            size=size,
                        )
                    ]
                else:
                    loss_dict[name] = "mae"
                    loss_weights[name] = 1.2

            elif name == "pos_lin":
                loss_dict[name] = "mae"
                loss_weights[name] = 1.0

            elif name == "thigmo":
                loss_dict[name] = "mae"
                loss_weights[name] = getattr(self.params, "thigmo_weight", 1)

            elif name == "direction":
                loss_dict[name] = "binary_crossentropy"
                loss_weights[name] = getattr(self.params, "direction_weight", 2)
                metrics_dict[name] = ["accuracy"]

            elif name == "hd":
                # cyclic mae for head direction (radians)
                loss_dict[name] = CyclicMAE(
                    high=getattr(self.params, "high_rad", 2 * np.pi), **loss_kwargs
                )
                loss_weights[name] = getattr(self.params, "hd_weight", 0.8)

            elif name == "speed":
                loss_dict[name] = "mae"
                loss_weights[name] = getattr(self.params, "speed_weight", 1)

            elif name == "latent_contrastive":
                behav_structure = {
                    k: v
                    for k, v in self.target_structure.items()
                    if k != "latent_contrastive"
                }  # remove latent from the behavioral structure, as we want to predict the full range of coordinates for the contrastive loss
                loss_dict[name] = ContrastiveRegressionLoss(
                    target_structure=behav_structure,
                    temperature=getattr(self.params, "temperature", 0.07),
                    sigma=getattr(self.params, "sigma_contrastive", 0.05),
                    l_function_params=self.lfunction_layer_params,
                    learnable_temperature=self.learnable_contrastive_temperature,
                    temperature_floor=getattr(
                        self.params, "contrastive_temperature_floor", 1e-3
                    ),
                    temperature_max=getattr(
                        self.params, "contrastive_temperature_max", 1.0
                    ),
                    **loss_kwargs,
                )
                loss_weights[name] = getattr(self.params, "contrastive_weight", 0.8)
                metrics_dict[name] = [
                    ContrastiveWeightsMonitor(
                        loss_instance=loss_dict[name],
                        size=size,
                    )
                ]

            else:
                warnings.warn(
                    f"Output name '{name}' not recognized. No loss or metrics will be set for this output."
                )
                loss_dict[name] = None
                loss_weights[name] = 0

        return loss_dict, loss_weights, metrics_dict

    def _build_model(self, **kwargs):
        """
        Build the full model architecture, including spike encoders, LSTM or Transformer layers, and output heads based on the target structure.
        This method initializes the necessary layers and constructs the model based on the provided parameters and configurations.

        kwargs:
            - isTransformer: bool, optional, default False
                Whether to use a Transformer architecture instead of LSTM.
            - dim_factor: int, optional, default 1
                Factor to increase the dimension of the Transformer if needed.
            - project_transformer: bool, optional, default True
                Whether to project the Transformer output to match the sequence output dimension.
            - dropoutCNN: float, optional, default self.params.dropoutCNN
        """

        self.isTransformer = kwargs.get(
            "isTransformer", getattr(self.params, "isTransformer", False)
        )
        self.dim_factor = getattr(
            self.params, "dim_factor", 1
        )  # factor to increase the dimension of the transformer if needed
        self.project_transformer = (
            getattr(self.params, "project_transformer", False) and self.isTransformer
        )
        print("dim_factor:", self.dim_factor)
        print(
            "project transformer:",
            self.project_transformer,
        )

        ### Description of layers here
        with nnUtils.get_device_context(self.deviceName):
            self.inputsToSpikeNets = [
                tf.keras.layers.Input(
                    shape=(
                        self.max_spikes_per_group,  # maxNbOfSpikes in group
                        self.params.nChannelsPerGroup[group],
                        32,
                    ),
                    name="group" + str(group),
                )
                for group in range(self.params.nGroups)
            ]

            self.inputGroups = tf.keras.layers.Input(
                shape=(self.max_nb_spikes,), name="groups", dtype=tf.int32
            )
            self.indices = [
                tf.keras.layers.Input(
                    shape=(self.max_nb_spikes,),
                    name="indices" + str(group),
                    dtype=tf.int32,
                )
                for group in range(self.params.nGroups)
            ]

            # Declare spike nets for the different groups:
            conv_dim = 2 if getattr(self.params, "use_conv2d", False) else 1
            spikeNetClass = SpikeNet1D if conv_dim == 1 else SpikeNet2D
            self.spikeNets = [
                # tf.keras.layers.TimeDistributed(
                spikeNetClass(
                    nChannels=self.params.nChannelsPerGroup[group],
                    device=self.deviceName,
                    nFeatures=self.params.nFeatures,
                    number=str(group),
                    batch_normalization=False,
                    reduce_dense=getattr(self.params, "reduce_dense", False),
                    no_cnn=getattr(self.params, "no_cnn", False),
                    apply_input_normalization=not self.preprocess_normalization,
                    name=f"spikeNet_{group}",
                )
                for group in range(self.params.nGroups)
            ]
            self.spike_encoder = SpikeEncoder(
                self.spikeNets,
                self.params,
                self.max_nb_spikes,
                self.max_spikes_per_group,
                conv_dim=conv_dim,
                deviceName=self.deviceName,
            )
            self.spike_sequence_processor = SpikeSequenceProcessor(
                spike_encoder=self.spike_encoder,
                n_groups=self.params.nGroups,
                n_features=self.params.nFeatures,
                max_spikes_per_group=self.max_spikes_per_group,
                max_nb_spikes=self.max_nb_spikes,
                dim_factor=self.dim_factor,
                device=self.deviceName,
                params=self.params,
                name="spike_sequence_processor",
            )

            if getattr(self.params, "use_waveform_autoencoder", False):
                # decoder part of the VAE for waveform reconstruction
                self.waveform_decoder = MaskedSequential(
                    [
                        tf.keras.layers.Dense(
                            self.params.sequence_output_dim,
                            activation="silu",
                            name="recon_dense_1",
                        ),
                        tf.keras.layers.Dense(
                            max(self.params.nChannelsPerGroup) * 32,
                            activation="linear",
                            name="recon_out",
                        ),
                    ],
                    name="waveform_decoder",
                    no_mask_return=False,
                )
            if self.project_transformer:
                self.transformer_projection = tf.keras.layers.Dense(
                    self.params.sequence_output_dim,
                    activation="linear",
                    name="transformer_projection",
                )

            self.anatomical_embedding = AnatomicalEmbedding(
                n_groups=self.params.nGroups,
                embed_dim=self.params.sequence_output_dim,
                name="anatomical_embedding",
            )

            if getattr(self.params, "use_group_attention_fusion", False):
                # 2. Initialize the Group Attention Fusion layer
                # TODO: deprecated, remove ?
                self.group_fusion = GroupAttentionFusion(
                    n_groups=self.params.nGroups,
                    embed_dim=self.params.nFeatures,
                    num_heads=4,
                    device=self.deviceName,
                    name="group_fusion",
                )
            self.dropoutLayer = tf.keras.layers.Dropout(
                kwargs.get("dropoutCNN", self.params.dropoutCNN)
            )
            self.lstmdropOutLayer = tf.keras.layers.Dropout(
                kwargs.get("dropoutLSTM", self.params.dropoutLSTM)
            )
            self.token_dropout_rate = float(
                kwargs.get(
                    "token_dropout_rate",
                    getattr(self.params, "token_dropout_rate", 0.10),
                )
            )

            # LSTMs
            if (
                not hasattr(self.params, "sequence_output_dim")
                or self.params.sequence_output_dim is None
            ):
                # Backward-compat default used by transformer and output heads.
                if self.isTransformer:
                    self.params.sequence_output_dim = getattr(
                        self.params, "nFeatures", 64
                    ) * getattr(self.params, "dim_factor", 1)
                else:
                    self.params.sequence_output_dim = getattr(
                        self.params,
                        "lstmSize",
                        getattr(self.params, "nFeatures", 64),
                    )
            if not self.isTransformer:
                self.params.sequence_output_dim = self.params.lstmSize

                lstm_layers_list = []
                for ilayer in range(self.params.lstmLayers):
                    # For all layers except the last one, return sequences = True
                    return_sequences = ilayer != self.params.lstmLayers - 1

                    lstm_layers_list.append(
                        tf.keras.layers.LSTM(
                            self.params.sequence_output_dim,
                            return_sequences=return_sequences,
                        )
                    )
                    # Add dropout after each LSTM layer except the last one
                    if return_sequences:
                        lstm_layers_list.append(
                            tf.keras.layers.Dropout(
                                kwargs.get("dropoutLSTM", self.params.dropoutLSTM)
                            )
                        )

                self.lstm_net = MaskedSequential(
                    lstm_layers_list, name="lstm_net", no_mask_return=True
                )

            else:
                self.isTransformer = True

                self.positional_encoding_type = getattr(
                    self.params, "positional_encoding_type", "sinusoidal"
                )
                if self.positional_encoding_type == "sinusoidal":
                    pos_encoding = PositionalEncoding(
                        max_len=self.max_nb_spikes,
                        d_model=self.params.sequence_output_dim,
                        device=self.deviceName,
                        name="positional_encoding",
                    )
                elif self.positional_encoding_type == "ordinal":
                    pos_encoding = OrdinalPositionalEncoding(
                        max_len=self.max_nb_spikes,
                        d_model=self.params.sequence_output_dim,
                        device=self.deviceName,
                        name="ordinal_positional_encoding",
                    )
                else:
                    raise ValueError(
                        f"Unknown positional_encoding_type: {self.positional_encoding_type}. Must be 'sinusoidal' or 'ordinal'."
                    )
                # Transformer Encoder (Part 1: up to pooling)
                encoder_layers = []
                encoder_layers.append(pos_encoding)
                weight_decay = float(getattr(self.params, "weight_decay_layers", 0.0))

                for i in range(self.params.lstmLayers):
                    encoder_layers.append(
                        TransformerEncoderBlock(
                            d_model=self.params.sequence_output_dim,
                            num_heads=self.params.nHeads,
                            ff_dim1=self.params.ff_dim1,
                            dropout_rate=self.params.dropoutLSTM,
                            weight_decay=weight_decay,
                            device=self.deviceName,
                            residual=kwargs.get("transformer_residual", True),
                            name=f"transformer_encoder_block_{i}",
                        )
                    )
                encoder_layers.append(
                    tf.keras.layers.LayerNormalization(
                        epsilon=1e-6, name="transformer_output_norm"
                    )
                )

                self.transformer_encoder = MaskedSequential(
                    encoder_layers, name="transformer_encoder", no_mask_return=False
                )

                # Add Pooling Layer after Encoder
                self.global_pool = MaskedGlobalAveragePooling1D(
                    device=self.deviceName, name="masking_pooling"
                )

                self.use_multi_token = getattr(
                    self.params, "use_multi_token_density", False
                )
                self.k_steps = getattr(
                    self.params,
                    "k_steps",
                    nnUtils.get_k_steps_params(self.params.windowSizeMS)[0],
                )
                if self.use_multi_token:
                    print(f"Using multi-token density head with k_steps={self.k_steps}")

                # Transformer Decoder/Projector (Part 2: dense layers)
                self.transformer_decoder = MaskedSequential(
                    [
                        tf.keras.layers.Dense(
                            int(self.params.TransformerDenseSize1),
                            kernel_regularizer=tf.keras.regularizers.l2(weight_decay),
                            activation="silu",
                        ),  # custom loss for heatmaps
                        tf.keras.layers.Dropout(self.params.dropoutLSTM),
                        tf.keras.layers.Dense(
                            int(self.params.TransformerDenseSize2),
                            kernel_regularizer=tf.keras.regularizers.l2(weight_decay),
                            activation="silu",
                        ),
                    ],
                    name="transformer_decoder",
                    no_mask_return=True,  # the transformer decoder should not be masked, as it operates on the full latent representation after pooling
                )

            # Used as inputs to already compute the loss in the forward pass and feed it to the loss network.
            self.epsilon = tf.constant(10 ** (-8))

            # Define named outputs heads based on target structure
            self.heads = {}
            for name, spec in self.target_structure.items():
                if name == "pos_2d" and self.use_multi_token:
                    grid_size = kwargs.get(
                        "grid_size",
                        getattr(self.params, "GaussianGridSize", DEFAULT_GRIDSIZE),
                    )
                    self.multi_token_head = MultiTokenSpatialDensityHead(
                        dense_size_1=self.params.TransformerDenseSize1,
                        dense_size_2=self.params.TransformerDenseSize2,
                        k_steps=self.k_steps,
                        d_model=self.params.sequence_output_dim,
                        grid_size=grid_size,
                        n_bins=grid_size[0] * grid_size[1],
                        num_heads=self.params.nHeads,
                        positional_encoding_type=self.positional_encoding_type,
                        name="multi_token_density_head",
                    )
                    continue
                if name == "pos_2d" and getattr(self.params, "GaussianHeatmap", False):
                    # GaussianHeatmap is already defined in setup_gaussian_heatmap
                    continue
                elif name == "latent_contrastive" and getattr(
                    self.params, "contrastive_loss", False
                ):
                    # we just need to add a layer norm
                    self.heads[name] = MaskedSequential(
                        [
                            tf.keras.layers.Dense(
                                self.params.sequence_output_dim // 2,
                                name=name + "_dense1",
                                kernel_regularizer="l2",
                            ),
                            tf.keras.layers.LayerNormalization(name=name + "_ln"),
                            tf.keras.layers.Activation("relu", name=name + "_relu"),
                            tf.keras.layers.Dense(
                                spec["dim"],
                                activation=spec["activation"],
                                name=name + "_dense2",
                                kernel_regularizer="l2",
                            ),
                        ],
                        name=name + "_head",
                        no_mask_return=True,  # the contrastive head should not be masked, as it operates on the full latent representation
                    )
                else:
                    self.heads[name] = MaskedSequential(
                        [
                            tf.keras.layers.Dense(
                                self.params.sequence_output_dim // 2,
                                activation="silu",
                                name=name + "_dense1",
                                kernel_regularizer=None,
                            ),
                            tf.keras.layers.Dense(
                                spec["dim"],
                                activation=spec["activation"],
                                name=name + "_dense2",
                                kernel_regularizer=None,
                            ),
                        ],
                        name=name + "_head",
                        no_mask_return=True,
                    )

            if self.learnable_contrastive_temperature:
                self.contrastive_temperature_layer = LearnableTemperature(
                    initial_temperature=getattr(self.params, "temperature", 0.07),
                    min_temperature=getattr(
                        self.params, "contrastive_temperature_floor", 0.03
                    ),
                    max_temperature=getattr(
                        self.params, "contrastive_temperature_max", 0.2
                    ),
                    name="contrastive_temperature_layer",
                )
            else:
                self.contrastive_temperature_layer = None

            # Outputs
            print("Output dimension:", self.params.dimOutput)

            self.dim_factor = getattr(
                self.params, "dim_factor", 1
            )  # factor to increase the dimension of the transformer if needed

            self.ProjectionInMazeLayer = UMazeProjectionLayer(
                grid_size=kwargs.get(
                    "grid_size",
                    getattr(self.params, "GaussianGridSize", DEFAULT_GRIDSIZE),
                ),
                maze_params=self.maze_params,
                dtype="float32",
            )

            # Gather the full model
            self.generate_kwargs = kwargs
            outputs = self.generate_model(**kwargs)
            # Build two models
            # One just described, with two objective functions corresponding
            # to both position and predicted losses
            self.model = self.compile_model(
                outputs, modelName="FullModel.pdf", **kwargs
            )
            self.extract_transformer_and_output_model()
            self.extract_cnn_model()
            self.extract_transformer_only_model()
            # TODO: add option to add independent losses to the model ?

            # In theory, the predicted loss could be not learning enough in the first network (optional)
            # Second only with loss corresponding to predicted loss
            if kwargs.get("isPredLoss", False):
                self.predLossModel = self.compile_model(
                    outputs, predLossOnly=True, modelName="predLossModel.pdf", **kwargs
                )

    def apply_transformer_architecture(
        self, allFeatures, allFeatures_raw, mymask, **kwargs
    ):
        """
        Shared transformer logic that can be called from both generate_model and extract_transformer_model.
        This ensures the transformer architecture is defined only once.

        Args:
            allFeatures: Features after dropout (batch_size, seq_len (ie maxNbOfSpikes), feature_dim * nGroups)
            allFeatures_raw: Raw features before dropout (for sumFeatures calculation)
            mymask: Attention mask (batch_size, seq_len)
            **kwargs: Additional arguments

        Returns:
            tuple: (output, sumFeatures)
            output: Sequence Output before final dense layers (batch_size, TransformerDenseSize2)
            sumFeatures: Sum of masked raw features (batch_size, feature_dim * nGroups)
        """
        x = allFeatures

        # 1. Get the full 3D sequence from the encoder
        sequence_output = self.transformer_encoder(x, mask=mymask)

        # # 2. Pool it to 2D for the standard decoder
        # pooled_latent = self.global_pool(sequence_output)
        #
        # # 3. Pass the 2D pooled latent to the decoder (Locks shape to 2D)
        # decoded_x = self.transformer_decoder(pooled_latent)
        #
        # # 4. Standard diagnostics
        sumFeatures = kops.sum(allFeatures_raw, axis=1)

        # Return sequence_output (3D) so generate_model can route it to the multi-token head!
        # return decoded_x, sequence_output, sumFeatures
        return sequence_output, sumFeatures

    def apply_lstm_architecture(self, allFeatures, sumFeatures, mymask, **kwargs):
        """
        Shared lstm logic that can be called from generate_model.
        This ensures the lstm architecture is defined only once.

        Args:
            allFeatures: Features after dropout (batch_size, seq_len, feature_dim)
            mymask: Attention mask (batch_size, seq_len)
            **kwargs: Additional arguments

        Returns:
            tuple: (myoutputPos, outputPredLoss, output, sumFeatures)
        """

        output = None

        # Apply LSTM Sequential Model
        # Masking is propagated automatically if layers support masking.
        # However, LSTM layers in Sequential expect mask to be propagated.
        output = self.lstm_net(allFeatures, mask=mymask)

        final_output = output

        return final_output, sumFeatures

    def generate_model(self, **kwargs):
        """
        Updated generate_model using vectorized group encoding and
        global sequence reconstruction.
        """
        with nnUtils.get_device_context(self.deviceName):
            # Prepare inputs for the processor
            # Expects: [inputsToSpikeNets...] + [indices...] + [inputGroups]
            processor_inputs = (
                self.inputsToSpikeNets + self.indices + [self.inputGroups]
            )

            # Call the processor - From single spikes to features sequence
            (
                embedded_features,
                mymask,
                sumFeatures,
                raw_sequence,
                group_latents_raw,
                gathered_raw_waveforms,
            ) = self.spike_sequence_processor(processor_inputs)
            embedded_features._keras_mask = (
                mymask  # Ensure the mask is set for downstream layers
            )

            # VQ bottleneck is now part on spike sequence processor, so we just project our words in higher dimension
            x = embedded_features
            if self.project_transformer:
                x = self.transformer_projection(x)
            x = self.anatomical_embedding([x, self.inputGroups])
            x._keras_mask = mymask

            # VQ Bottleneck on non-embedded features (no shank ID)
            if getattr(self.params, "use_waveform_autoencoder", False):
                print("Using waveform autoencoder for reconstruction.")
                recon_features = self.waveform_decoder(x, mask=mymask)
                recon_features_after_loss = UnsupervisedReconstructionLoss(
                    loss_weight=1.0
                )([recon_features, gathered_raw_waveforms, mymask])
            # size is (NbBatch, NbTotSpikeDetected, nGroups*nFeatures/embed_dim)

            # renormalize the features to have zero mean and unit variance across the sequence dimension after anatomical embedding and dropout, but before LSTM/Transformer
            x = tf.keras.layers.LayerNormalization(
                epsilon=1e-6, name="transformer_input_norm"
            )(x)

            # On-the-fly Spike Token Dropout during training (drops entire spikes from attention & pooling)
            if mymask is not None and self.token_dropout_rate > 0.0:
                x, mymask = SpikeTokenDropout(
                    rate=self.token_dropout_rate, name="token_dropout"
                )([x, mymask])

            x._keras_mask = mymask

            allFeatures_raw = raw_sequence
            transformer_input = self.lstmdropOutLayer(x)
            transformer_input._keras_mask = mymask

            if not self.isTransformer:
                sequence_output, sumFeatures = self.apply_lstm_architecture(
                    transformer_input, sumFeatures, mymask, **kwargs
                )
            else:
                sequence_output, sumFeatures = self.apply_transformer_architecture(
                    transformer_input, allFeatures_raw, mymask, **kwargs
                )

            pooled_latent = self.global_pool(sequence_output)

            # 5. Create final heads branching from x, removing all masks
            outputs = {}
            for name, head_layer in self.heads.items():
                out = head_layer(pooled_latent)
                if (
                    name == "latent_contrastive"
                    and self.contrastive_temperature_layer is not None
                ):
                    temp = self.contrastive_temperature_layer(out)
                    out = kops.concatenate([out, temp], axis=-1)
                if name == "pos_2d" and "pos" in self.params.target.lower():
                    # Check if heatmap or raw regression
                    if not getattr(self.params, "GaussianHeatmap", False):
                        out = self.ProjectionInMazeLayer(out)

                outputs[name] = UnMaskingLayer(name=name, dtype="float32")(out)

            if "pos_2d" in self.target_structure:
                if self.use_multi_token:
                    # Branch A: Full sequence goes to Multi-Token Head
                    out_heatmap = self.multi_token_head(
                        sequence_output, mask=mymask
                    )  # multi head can work directly with transformer output
                    outputs["pos_2d"] = UnMaskingLayer(name="pos_2d", dtype="float32")(
                        out_heatmap
                    )
                elif getattr(self.params, "GaussianHeatmap", False):
                    # Branch B: Standard single-step heatmap
                    decoded_x = self.transformer_decoder(
                        pooled_latent
                    )  # moved legacy transformer decoder to here to generate heatmap from pooled latent
                    out_heatmap = self.GaussianHeatmap(decoded_x)
                    outputs["pos_2d"] = UnMaskingLayer(name="pos_2d", dtype="float32")(
                        out_heatmap
                    )

            # for debugging, we can also output the latent sequence before pooling
            # outputs["latent_output_sequence"] = UnMaskingLayer(
            #     name="latent_output_sequence", dtype="float32"
            # )(sequence_output)

            outputs["latent_output_pooled"] = UnMaskingLayer(
                name="latent_output_pooled", dtype="float32"
            )(pooled_latent)

            if getattr(self.params, "use_waveform_autoencoder", False) and getattr(
                self.params, "use_vq_bottleneck", False
            ):
                outputs["spike_reconstruction"] = UnMaskingLayer(
                    name="spike_reconstruction", dtype="float32"
                )(recon_features_after_loss)

        return outputs

    def compile_model(
        self,
        outputs,
        modelName="FullModel.pdf",
        predLossOnly=False,
        jit_compile=False,
        **kwargs,
    ):
        """
        Compile the model with the desired losses and optimizer.
        The model is then plotted and saved in the results folder.

        Parameters
        ----------
        outputs : dict of tensors
        modelName : str (default "FullModel.png")
        predLossOnly : bool (default False)

        Returns
        -------
        model : tf.keras.Model
        """

        self.jit_compile = jit_compile
        self.inputs = self.inputsToSpikeNets + self.indices + [self.inputGroups]
        self.tmp_outputs = outputs.copy()
        if "latent_contrastive" in outputs:
            self.viz_encoder = tf.keras.Model(
                inputs=self.inputs,
                outputs=self.tmp_outputs["latent_output_pooled"],
                name="SpikeNetEncoderModel",
            )

        tmp_outputs = outputs.copy()
        self.outputs = tmp_outputs

        # Initialize and plot the model
        self.outNames = list(tmp_outputs.keys())
        # Remove any outputCNN keys from self.outNames during init/compilation
        self.outNames = [
            name for name in self.outNames if not name.startswith("outputCNN")
        ]

        model = tf.keras.Model(
            inputs=self.inputs, outputs=self.outputs, name="SpikeNetEncoderDecoderModel"
        )

        # Compile the model
        # TODO: use params.optimizer instead of hardcoding RMSprop
        self.optimizer = tf.keras.optimizers.AdamW(
            learning_rate=kwargs.get("lr", self.params.learningRates[0]),
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07,
            weight_decay=getattr(self.params, "weight_decay", 1e-4),
            # global_clipnorm=getattr(self.params, "global_clipnorm", 1.0),
            clipnorm=getattr(self.params, "clipnorm", 1.0),
        )
        # TODO: something with mixed precision and keras policy ?

        # Filter kwargs for loss initialization - remove everything except name and reduction
        known_loss_args = ["name", "reduction", "batch_size"]
        loss_kwargs = {k: v for k, v in kwargs.items() if k in known_loss_args}

        self.loss_dict, self.loss_weights, self.metrics_dict = (
            self._parse_loss_and_metrics_dict(**loss_kwargs)
        )

        if predLossOnly:
            # compile for predLoss only if requested
            # For now, we reuse the same logic but filters could be applied if needed
            model.compile(
                optimizer=self.optimizer,
                loss=self.loss_dict,
                loss_weights=self.loss_weights,
                metrics=self.metrics_dict,
                jit_compile=jit_compile,
            )
        else:
            model.compile(
                optimizer=self.optimizer,
                loss=self.loss_dict,
                loss_weights=self.loss_weights,
                metrics=self.metrics_dict,
                jit_compile=jit_compile,
            )
            # Get internal names of losses
        if (
            not os.path.exists(os.path.join(self.projectPath.experimentPath, modelName))
            or 1 < 2
        ):
            try:
                tf.keras.utils.plot_model(
                    model,
                    to_file=(os.path.join(self.projectPath.experimentPath, modelName)),
                    show_shapes=True,
                    show_layer_names=True,
                    show_dtype=True,
                    expand_nested=True,
                )
            except Exception as e:
                print("Could not plot the model:", e)
        return model

    def _get_latent_output_model(self):
        """Return a model that exposes the hidden latent_output tensor."""
        latent_model = getattr(self, "viz_encoder", None)
        if latent_model is not None:
            return latent_model

        if not hasattr(self, "model"):
            return None

        try:
            latent_tensor = self.model.get_layer("latent_output_pooled").output
        except Exception:
            return None

        latent_model = tf.keras.Model(
            inputs=self.model.inputs,
            outputs=latent_tensor,
            name="SpikeNetLatentOutputModel",
        )
        self.viz_encoder = latent_model
        return latent_model

    def _predict_latent_output(self, dataset, verbose=0):
        """Predict latent_output for a dataset that may include targets."""
        latent_model = self._get_latent_output_model()
        if latent_model is None:
            return None

        latent_dataset = dataset
        element_spec = getattr(dataset, "element_spec", None)
        if isinstance(element_spec, tuple) and len(element_spec) == 2:
            latent_dataset = dataset.map(lambda inputs, targets: inputs)

        return latent_model.predict(latent_dataset, verbose=verbose)

    def train(
        self,
        behaviorData: Dict[str, np.ndarray],
        **kwargs,
    ):
        """
        Train the network on the dataset.
        The training is done in two steps:
        - First we train the full model on the position loss and the uncertainty loss
        - Then we train the loss predictor model on the predicted loss

        Parameters
        ----------
        behaviorData : dict of arrays containing the times, the feature True...
        onTheFlyCorrection : bool (default False) : normalize the position data on the fly
        windowSizeMS : int (default 36) : size of the window in milliseconds
        scheduler : str (default "decay") : scheduler type to use for the learning rate
        isPredLoss : bool (default True) : whether to train the loss predictor model
        earlyStop : bool (default False) : whether to use early stopping during training
        load_model : bool (default False) : whether to load a previously trained model if it exists
        **kwargs : dict, optional
            Additional parameters for the training, such as batch size, scheduler, learning rate, load_model etc.
            l_function : func, needed for dense weight regularization

        Returns
        -------
        None
        """

        ### Create neccessary arrays
        windowSizeMS = kwargs.pop("windowSizeMS", 36)
        if isinstance(windowSizeMS, list) and len(windowSizeMS) > 1:
            print("Multiple window sizes provided:", windowSizeMS)
            winMS_max = max(windowSizeMS)
        elif isinstance(windowSizeMS, list) and len(windowSizeMS) == 1:
            winMS_max = max(windowSizeMS)
        else:
            winMS_max = windowSizeMS

        scheduler = kwargs.get("scheduler", "cosine")
        isPredLoss = kwargs.get("isPredLoss", False)
        earlyStop = kwargs.get("earlyStop", False)
        strideFactor = kwargs.get("strideFactor", 1)

        load_model = kwargs.get("load_model", False)
        fine_tune = kwargs.get("fine_tune", False)

        if not isinstance(windowSizeMS, int):
            winMS_max = int(winMS_max)

        epochMask = {}
        totMask = {}
        csvLogger = {}
        checkpointPath = {}

        # Manage folders
        os.makedirs(os.path.join(self.folderModels, str(winMS_max)), exist_ok=True)
        os.makedirs(os.path.join(self.folderResult, str(winMS_max)), exist_ok=True)
        os.makedirs(os.path.join(self.folderResultSleep, str(winMS_max)), exist_ok=True)
        os.makedirs(
            os.path.join(self.folderModels, str(winMS_max), "full"), exist_ok=True
        )
        os.makedirs(
            os.path.join(self.folderModels, str(winMS_max), "savedModels"),
            exist_ok=True,
        )
        if len(behaviorData["Times"].get("lossPredSetEpochs", [])) > 0 and isPredLoss:
            os.makedirs(
                os.path.join(self.folderModels, str(winMS_max), "predLoss"),
                exist_ok=True,
            )
            csvLogger["predLoss"] = tf.keras.callbacks.CSVLogger(
                os.path.join(
                    self.folderModels,
                    str(winMS_max),
                    "predLoss",
                    "predLossmodel.log",
                )
            )
        # Manage callbacks
        csvLogger["full"] = tf.keras.callbacks.CSVLogger(
            os.path.join(self.folderModels, str(winMS_max), "full", "fullmodel.log")
        )
        for key in csvLogger.keys():
            checkpointPath[key] = os.path.join(
                self.folderModels,
                str(winMS_max),
                key,
                "cp.weights.h5",
            )

        ## Get speed filter:
        speedMask = behaviorData["Times"]["speedFilter"]

        # Manage masks
        epochMask["train"] = inEpochsMask(
            behaviorData["positionTime"][:, 0], behaviorData["Times"]["trainEpochs"]
        )
        epochMask["test"] = inEpochsMask(
            behaviorData["positionTime"][:, 0], behaviorData["Times"]["testEpochs"]
        )
        if len(behaviorData["Times"].get("lossPredSetEpochs", [])) > 0 and isPredLoss:
            epochMask["predLoss"] = inEpochsMask(
                behaviorData["positionTime"][:, 0],
                behaviorData["Times"]["lossPredSetEpochs"],
            )
        for key in epochMask.keys():
            totMask[key] = speedMask * epochMask[key]
            print(
                f"applied speed filter to {key} mask, resulting in {np.sum(totMask[key])} samples."
            )

        augmentation_config = NeuralDataAugmentation(device=self.deviceName, **kwargs)

        ## Get datasets
        if strideFactor > 1:
            filename = f"dataset_stride{str(winMS_max)}_factor{str(strideFactor)}.tfrec"
        else:
            filename = f"dataset_stride{str(winMS_max)}.tfrec"

        # Compute normalization stats if requested
        if kwargs.get("normalize", False):
            print("Normalization requested. Computing statistics from training data...")
            norm_filename = os.path.join(
                self.folderResult, str(winMS_max), "normalization_stats.pkl"
            )
            if os.path.exists(norm_filename):
                print(
                    f"Found existing dataset stats at {os.path.basename(norm_filename)}. Loading it to compute normalization statistics..."
                )
                with open(norm_filename, "rb") as f:
                    self.normalization_stats = pickle.load(f)
            else:
                # Use the raw training pipeline as the statistics source.
                ds_stats, _ = self._dataset_loading_pipeline(
                    filename,
                    winMS_max,
                    behaviorData,
                    totMask,
                    augmentation_config=None,
                    enable_augmentation=False,
                    oversampling_resampling=False,
                    return_datasets=True,
                    shuffle=True,
                    is_interleaving_subdataset=True,
                    normalize_in_pipeline=False,  # we want the raw data stats, without any normalization applied in the pipeline
                )

                if "train" in ds_stats and ds_stats["train"] is not None:
                    means, stds, max_nb_spikes = self.compute_normalization_stats(
                        ds_stats["train"], winMS_max
                    )
                    self.normalization_stats = (means, stds, max_nb_spikes)
                    with open(norm_filename, "wb") as f:
                        pickle.dump(self.normalization_stats, f)

            use_pipeline_normalization = kwargs.get(
                "normalize_in_pipeline", self.preprocess_normalization
            )

            for g in range(self.params.nGroups):
                spike_net = self.spikeNets[g]

                if use_pipeline_normalization:
                    # we'll add it in the dataset loading/augmentation pipeline, so we dont need to set it in the model layers.
                    continue

                # If not using pipeline normalization, we set the computed stats directly in the model layers (legacy mode).
                input_normalization = getattr(spike_net, "input_normalization", None)
                if input_normalization is not None:
                    print(
                        f"Setting normalization weights for group {g} in the model layers..."
                    )
                    input_normalization.set_weights(
                        [
                            np.asarray(means[g], dtype=np.float32),
                            np.asarray(np.square(stds[g]), dtype=np.float32),
                            np.asarray(1.0, dtype=np.float32),
                        ]
                    )

            if use_pipeline_normalization:
                self.set_input_normalization_mode(False)
                augmentation_config.normalize = False
                print(
                    "Normalization statistics computed and applied in the preprocessing pipeline."
                )
            else:
                print(
                    "Normalization statistics computed and updated in MODEL layers (legacy mode)."
                )

        useSpeedMask = kwargs.pop("useSpeedMask", True)
        if isinstance(windowSizeMS, int) or len(windowSizeMS) == 1:
            datasets, counts = self._dataset_loading_pipeline(
                filename,
                winMS_max,
                behaviorData,
                totMask,
                augmentation_config,
                useSpeedMask=useSpeedMask,
                **kwargs,
            )
        elif isinstance(windowSizeMS, list):

            def get_interleaved_dataset(
                window_sizes: list,
                weights: Optional[list] = None,
                **kwargs,
            ):
                sub_datasets_train = []
                sub_datasets_test = []
                sub_counts = []
                print(
                    "Loading and preparing interleaved datasets for window sizes:",
                    window_sizes,
                )

                # Inside get_interleaved_dataset, when weights is None:
                if weights is None and len(window_sizes) > 1:
                    raw_w = np.sqrt(np.asarray(window_sizes, dtype=np.float32))
                    weights = (raw_w / np.sum(raw_w)).tolist()
                    print(
                        f"Auto-computed multi-window sampling weights for {window_sizes}: {[round(w, 3) for w in weights]}"
                    )

                ## Get datasets
                for ws in window_sizes:
                    # TODO: create helper function to generate the filename based on window size and stride factor, to avoid code duplication ?

                    windowStride, tmp_stride_factor = get_stride_from_args(
                        ws, strideFactor
                    )

                    print(
                        f"Processing window size {ws} ms with stride factor {tmp_stride_factor}..."
                    )
                    if tmp_stride_factor > 1:
                        filename = f"dataset_stride{str(ws)}_factor{str(tmp_stride_factor)}.tfrec"
                    else:
                        filename = f"dataset_stride{str(ws)}.tfrec"

                    # Call your existing pipeline for each window size
                    # Note: Ensure you disable .repeat() and .batch() inside the pipeline
                    # so you can interleave individual examples first.
                    ds, counts = self._dataset_loading_pipeline(
                        filename,
                        ws,
                        behaviorData,
                        totMask,
                        augmentation_config,
                        is_interleaving_subdataset=True,
                        useSpeedMask=useSpeedMask,
                        **kwargs,
                    )
                    if "train" in ds:
                        sub_datasets_train.append(ds["train"])
                    if "test" in ds:
                        sub_datasets_test.append(ds["test"])
                    sub_counts.append(counts)

                # Interleave them
                interleaved_ds_train = tf.data.Dataset.sample_from_datasets(
                    sub_datasets_train,
                    weights=weights,
                    stop_on_empty_dataset=False,
                    seed=42,
                )

                interleaved_ds_test = tf.data.Dataset.sample_from_datasets(
                    sub_datasets_test,
                    weights=weights,
                    stop_on_empty_dataset=True,
                    seed=42,
                )

                batch_size = kwargs.get("batch_size", self.params.batch_size)
                interleaved_ds_train = interleaved_ds_train.batch(
                    batch_size, drop_remainder=True
                )
                interleaved_ds_train = interleaved_ds_train.repeat().prefetch(4)

                interleaved_ds_test = interleaved_ds_test.batch(
                    batch_size, drop_remainder=True
                ).prefetch(4)

                interleaved_ds = {
                    "train": interleaved_ds_train,
                    "test": interleaved_ds_test,
                }

                return interleaved_ds, sub_counts

            datasets, subcounts = get_interleaved_dataset(
                sorted(windowSizeMS), **kwargs
            )
            counts = subcounts[windowSizeMS.index(max(windowSizeMS))]
        else:
            raise ValueError(
                "windowSizeMS must be either an int or a list of ints. Got {} of type: {}".format(
                    windowSizeMS, type(windowSizeMS)
                )
            )

        if kwargs.get("return_datasets", False):
            return datasets, counts

        if counts is not None and "train" in counts and counts["train"] is not None:
            # means we are augmenting the data on the fly, so we can visualize the distribution of the data and compute the balanced size after augmentation
            import termplotlib as tpl

            count_x, bin_edges = np.histogram(counts["train"], bins=40)
            fig = tpl.figure()
            fig.hist(
                count_x,
                bin_edges,
                grid=[15, 25],
                force_ascii=False,
            )
            fig.show()
            max_count = counts["train"].max()
            # we compute the balanced size, ie the size of the dataset after resampling if it was perfectly uniform
            print("Max count per bin in training set:", max_count)
            num_allowed_bins = np.sum(counts["train"] > 0)
            print("total num of allowed bins in training set:", num_allowed_bins)
            balanced_size = max_count * num_allowed_bins
            print("Balanced dataset size would be:", balanced_size)
            print(
                "Original training dataset size:",
                self.GaussianHeatmap.training_positions.shape[0],
            )
            n_aug = (
                kwargs.get("num_augmentations", 1)
                if kwargs.get("use_augmentation", False) or self.params.dataAugmentation
                else 1
            )

            # If keeping original, we have n_aug + 1 samples total
            n_total_aug = n_aug + 1 if kwargs.get("keep_original", False) else n_aug
            # In your main pipeline where you calculate steps_per_epoch:

            if isinstance(windowSizeMS, list) and len(windowSizeMS) > 1:
                total_balanced_size = 0
                for c in subcounts:
                    mc = c["train"].max()
                    actual_rep = np.ceil(
                        np.minimum(mc / np.maximum(c["train"], 1e-8), 15.0)
                    ).astype(int)
                    total_balanced_size += np.sum(c["train"] * actual_rep)

                steps_per_epoch = np.floor(
                    (total_balanced_size * n_total_aug) / (self.params.batch_size)
                ).astype(int)
            else:
                actual_rep_factors = np.ceil(
                    np.minimum(max_count / np.maximum(counts["train"], 1e-8), 15.0)
                ).astype(int)
                actual_balanced_size = np.sum(counts["train"] * actual_rep_factors)

                steps_per_epoch = np.floor(
                    (actual_balanced_size * n_total_aug) / (self.params.batch_size)
                ).astype(int)
        else:
            print(
                "no data augmentation or class balancing, using original dataset size for steps per epoch calculation"
            )
            num_train_samples = np.sum(totMask["train"])
            multiplier = len(windowSizeMS) if isinstance(windowSizeMS, list) else 1
            steps_per_epoch = np.floor(
                (num_train_samples * multiplier)
                / (self.params.batch_size * strideFactor)
            ).astype(int)

        print("Steps per epoch:", steps_per_epoch)
        raw_unique_steps = max(
            1, int(np.sum(totMask["train"]) // self.params.batch_size)
        )
        max_steps_cap = (
            raw_unique_steps * 12
        )  # ~4 passes over unique training frames per epoch
        if steps_per_epoch > max_steps_cap:
            print(
                f"Capping steps_per_epoch from {steps_per_epoch} -> {max_steps_cap} to prevent intra-epoch overfitting"
            )
            steps_per_epoch = max_steps_cap

        add_viz_callback = False
        if getattr(self.params, "contrastive_loss", False):
            ## prepare contrastive visualizer callback
            viz_batch = datasets["test"].take(5)
            viz_inputs = []
            viz_linpos = []
            has_linearizer = (
                getattr(self, "Linearizer", None) is not None
                and getattr(self.Linearizer, "pykeops_linearization", None) is not None
            )
            l_function = (
                self.Linearizer.pykeops_linearization if has_linearizer else None
            )

            for x, y in viz_batch.as_numpy_iterator():
                viz_inputs.append(x)
                pos_vals = np.asarray(y["latent_contrastive"])
                if "lin" in self.params.target.lower():
                    viz_linpos.append(pos_vals[:, 0])
                elif has_linearizer:
                    viz_linpos.append(l_function(pos_vals[:, :2])[1])
                else:
                    # Fallback for open-field / non-linearized targets: use X (or Euclidean norm)
                    viz_linpos.append(pos_vals[:, 0])

            try:
                viz_inputs = {
                    k: np.concatenate([batch[k] for batch in viz_inputs], axis=0)
                    for k in viz_inputs[0].keys()
                }
                try:
                    groups = viz_inputs["groups"]
                    neg1_counts = np.sum(groups == -1, axis=1)
                    best_row_idx = np.argmin(neg1_counts)
                except KeyError:
                    best_row_idx = None

                viz_linpos = np.concatenate(viz_linpos, axis=0)
                add_viz_callback = True
            except Exception as e:
                print(
                    f"not enough batches taken for visualization so will skip, error was: {e}"
                )

        ### Train the model(s)
        # Train
        for key in checkpointPath.keys():
            print("Training the", key, "model")
            loaded = False

            if load_model and os.path.exists(os.path.dirname(checkpointPath[key])):
                if key != "predLoss":
                    loaded = self.try_load_model(
                        winMS=winMS_max,
                        model_path=checkpointPath[key],
                        isPredLoss=False,
                    )
                    if loaded:
                        print(
                            "Loading the weights of the loss training model from",
                            checkpointPath[key],
                        )
            if loaded:
                print(
                    "loaded weights for", key, "model. Fine tune is set to", fine_tune
                )
                if (
                    os.path.exists(
                        os.path.join(
                            self.folderModels,
                            str(winMS_max),
                            "full",
                            "fullModelLosses.png",
                        )
                    )
                    or os.path.exists(
                        os.path.join(
                            self.folderModels,
                            str(winMS_max),
                            "predLoss",
                            "predLossModelLosses.png",
                        )
                    )
                ) and not fine_tune:
                    print(
                        "Loading previous losses from",
                        os.path.join(self.folderModels, str(winMS_max)),
                    )
                    continue
                if not fine_tune:
                    print(f"Model loaded for {key}, skipping directly to next.")
                    continue

            # -----------------------------------------------------------------
            # 1. ONLY load foundation weights on a FRESH run (not when loaded=True)
            # -----------------------------------------------------------------
            found_foundation_transformer = False
            if not loaded:
                if os.path.exists(
                    os.path.join(
                        Path(self.projectPath.folder).parent,
                        "foundation_transformer",
                        str(self.max_nb_spikes),
                        "transformer.keras",
                    )
                ):
                    try:
                        loaded_transformer = tf.keras.models.load_model(
                            os.path.join(
                                Path(self.projectPath.folder).parent,
                                "foundation_transformer",
                                str(self.max_nb_spikes),
                                "transformer.keras",
                            )
                        )
                        weights = loaded_transformer.get_weights()
                        self.transformer_only.set_weights(weights)
                        found_foundation_transformer = True
                        transformer_found = "transformer_only"
                    except Exception:
                        try:
                            loaded_transformer = tf.keras.models.load_model(
                                os.path.join(
                                    Path(self.projectPath.folder).parent,
                                    "foundation_transformer",
                                    str(self.max_nb_spikes),
                                    f"{self.target.lower()}_transformer.keras",
                                )
                            )
                            weights = loaded_transformer.get_weights()
                            self.full_transformer.set_weights(weights)
                            transformer_found = "full"
                            print(
                                f"loaded full foundation transformer weights for window size {winMS_max} ms"
                            )
                            found_foundation_transformer = True
                        except Exception as e:
                            print(
                                f"Could not load the foundation transformer for window size {winMS_max} ms, error: {e}"
                            )

                if any(
                    [
                        os.path.exists(
                            os.path.join(
                                Path(self.projectPath.folder).parent,
                                "foundation_transformer",
                                f"spike_net_nCh{num_ch}.weights.pkl",
                            )
                        )
                        for num_ch in self.params.nChannelsPerGroup
                    ]
                ):
                    for i, spike_net in enumerate(self.spikeNets):
                        try:
                            num_channels = self.params.nChannelsPerGroup[i]
                            with open(
                                os.path.join(
                                    Path(self.projectPath.folder).parent,
                                    "foundation_transformer",
                                    f"spike_net_nCh{num_channels}.weights.pkl",
                                ),
                                "rb",
                            ) as f:
                                loaded_weights = pickle.load(f)
                            spike_net.set_weights(loaded_weights)
                            print(
                                f"loaded foundation spike net weights for group {i} with {num_channels} channels"
                            )
                        except Exception as e:
                            print(
                                f"Could not load the foundation spike nets for window size {winMS_max} ms, error: {e}"
                            )

            # Create a callback that saves the model's weights
            cp_callback = tf.keras.callbacks.ModelCheckpoint(
                filepath=checkpointPath[key],
                monitor="val_pos_2d_loss",
                save_best_only=True,
                save_weights_only=True,
                mode="min",
                verbose=1,
            )

            # Manage learning rates schedule
            if loaded and fine_tune:
                fine_tune_lr = self.params.learningRates[0] / 10
                print(
                    f"Fine-tuning the model with a lower learning rate, set to {fine_tune_lr}"
                )
            elif loaded:
                print(
                    f"Loading the model with the initial learning rate {self.params.learningRates[0]}"
                )
                self.model.optimizer.learning_rate.assign(self.params.learningRates[0])

            if found_foundation_transformer and not loaded:
                # Fresh run (no cp.weights.h5): only freeze transformer_only, NOT full_transformer,
                # so the spatial readout head learns from Epoch 1!
                print(
                    "Loaded foundation transformer; freezing transformer_only encoder for Phase 1 while keeping readout heads trainable."
                )
                self.transformer_only.trainable = False
                self.transformer_decoder.trainable = True
                if hasattr(self, "multi_token_head"):
                    self.multi_token_head.trainable = True
                for head in self.heads.values():
                    head.trainable = True

                self.model.compile(
                    optimizer=self.optimizer,
                    loss=self.loss_dict,
                    loss_weights=self.loss_weights,
                    metrics=self.metrics_dict,
                    jit_compile=self.jit_compile,
                )

            effective_lrs = (
                [fine_tune_lr] if (loaded and fine_tune) else self.params.learningRates
            )
            LRScheduler = self.LRScheduler(
                lrs=effective_lrs,
                total_epochs=self.params.nEpochs,
                warmup_epochs=2
                if (loaded and fine_tune)
                else kwargs.get("warmup_epochs", 4),
                min_lr=kwargs.get("min_lr", 1e-6),
            )
            if scheduler == "fixed":
                schedule = tf.keras.callbacks.LearningRateScheduler(
                    LRScheduler.schedule_fixed
                )
            elif scheduler == "decay":
                schedule = tf.keras.callbacks.LearningRateScheduler(
                    LRScheduler.schedule_decay
                )
            elif scheduler == "cosine":
                schedule = tf.keras.callbacks.LearningRateScheduler(
                    LRScheduler.schedule_cosine_warmup
                )
            else:
                raise ValueError(
                    'Learning rate schedule is either "fixed", "decay" or "cosine"'
                )

            # NOTE: In case you need debugging, toggle this profiling line to True
            is_tbcallback = kwargs.get("tensorboard_callback", False) and self.debug
            self.log_dir = None
            if self.debug:
                print("Debugging mode is ON")
                if key != "predLoss":
                    ann_config = {
                        k: v
                        for k, v in self.params.__dict__.items()
                        if not k.startswith("_")
                        and not callable(v)
                        and not isinstance(v, (list, dict, set))
                        and not isinstance(v, np.ndarray)
                        and not isinstance(v, tf.Tensor)
                        and not isinstance(v, DataHelper)
                        and len(str(v)) < 1000
                    }

                    ann_config["loaded"] = loaded

                    prefix = "LOADED_" if loaded else ""

                    if self.debug:
                        from datetime import datetime

                        self.log_dir = os.path.join(
                            self.folderResult,
                            "logs",
                            str(winMS_max),
                            key,
                            datetime.now().strftime("%Y%m%d-%H%M%S"),
                        )
                    if is_tbcallback:
                        wandb.tensorboard.patch(
                            root_logdir=os.path.join(self.folderResult, "logs")
                        )
                        tf.profiler.experimental.start(
                            os.path.join(self.folderResult, "logs")
                        )

                        tb_callbacks = tf.keras.callbacks.TensorBoard(
                            log_dir=self.log_dir,
                            histogram_freq=1,
                            profile_batch=(10, 500),
                        )
                        print(f"starting tensorboard at {self.log_dir}")
                    run = wandb.init(
                        entity="touseul",
                        project="SoMuchBetter",
                        name=f"{prefix}{os.path.basename(os.path.dirname(self.projectPath.xml))}_{os.path.basename(self.projectPath.experimentPath)}_{key}_{winMS_max}ms",
                        notes=f"{os.path.basename(self.projectPath.experimentPath)}_{key}",
                        sync_tensorboard=is_tbcallback,
                        config=ann_config,
                    )

                    wandb_callback = WandbMetricsLogger()

            if key != "predLoss":
                if earlyStop:
                    warmup_epochs = kwargs.get("warmup_epochs", 3)
                    start_from_epoch = max(
                        self.params.earlyStop_start, warmup_epochs + 2
                    )
                    print(
                        f"will use early stopping starting from epoch {start_from_epoch}"
                    )
                    monitor_metric = (
                        "val_pos_2d_loss" if "pos_2d" in self.loss_dict else "val_loss"
                    )
                    es_callback = tf.keras.callbacks.EarlyStopping(
                        monitor=monitor_metric,
                        patience=5,
                        min_delta=0.002,
                        mode="min",
                        verbose=1,
                        restore_best_weights=True,
                        start_from_epoch=start_from_epoch,
                    )
                    callbacks = [
                        csvLogger[key],
                        cp_callback,
                        schedule,
                        MemoryUsageCallbackExtended(),
                    ]
                    if self.debug:
                        callbacks += [
                            WandBErrorMapCallback(
                                save_dir=self.log_dir if is_tbcallback else None,
                            ),
                        ]
                        if getattr(self.params, "contrastive_loss", False):
                            callbacks += [
                                ContrastiveMonitor(),
                                PlotContrastiveWeightsCallback(
                                    save_dir=self.log_dir if is_tbcallback else None,
                                ),
                            ]
                    if self.debug:
                        if (
                            getattr(self.params, "contrastive_loss", False)
                            and add_viz_callback
                        ):
                            callbacks.append(
                                ContrastiveVisualizer(
                                    viz_x=viz_inputs,
                                    viz_y=viz_linpos,
                                    encoder_model=self.viz_encoder,
                                    params=self.params,
                                    save_dir=self.log_dir if is_tbcallback else None,
                                    trial_idx=best_row_idx,
                                    device=self.deviceName,
                                ),
                            )
                        if getattr(self.params, "use_vq_bottleneck", False):
                            callbacks.append(
                                VQReconstructionCallback(
                                    val_dataset=datasets["test"],
                                    save_dir=os.path.join(
                                        self.log_dir, "vq_diagnostics"
                                    )
                                    if self.log_dir is not None
                                    else "vq_diagnostics",
                                    num_batches=8,
                                    plot_every_n_epochs=2,
                                    target_plot_group=0,
                                    log_to_wandb=True,
                                )
                            )
                        callbacks.append(
                            TransformerIdentityAuditCallback(
                                val_dataset=datasets["test"],
                                save_dir=os.path.join(
                                    self.folderResult,
                                    "logs",
                                    str(winMS_max),
                                    "transformer_audit",
                                ),
                            ),
                        )
                else:
                    callbacks = [
                        csvLogger[key],
                        cp_callback,
                        schedule,
                        MemoryUsageCallbackExtended(),
                    ]
                    if self.debug:
                        callbacks += [
                            WandBErrorMapCallback(
                                save_dir=self.log_dir if is_tbcallback else None,
                            ),
                        ]
                        if getattr(self.params, "contrastive_loss", False):
                            callbacks += [
                                ContrastiveMonitor(),
                                PlotContrastiveWeightsCallback(
                                    save_dir=self.log_dir if is_tbcallback else None,
                                ),
                            ]

                        if getattr(self.params, "use_vq_bottleneck", False):
                            callbacks.append(
                                VQReconstructionCallback(
                                    val_dataset=datasets["test"],
                                    save_dir=os.path.join(
                                        self.log_dir, "vq_diagnostics"
                                    )
                                    if self.log_dir is not None
                                    else "vq_diagnostics",
                                    num_batches=8,
                                    plot_every_n_epochs=2,
                                    target_plot_group=0,
                                    log_to_wandb=True,
                                )
                            )
                    if add_viz_callback and self.debug:
                        callbacks.append(
                            ContrastiveVisualizer(
                                viz_x=viz_inputs,
                                viz_y=viz_linpos,
                                encoder_model=self.viz_encoder,
                                params=self.params,
                                save_dir=self.log_dir if is_tbcallback else None,
                                trial_idx=best_row_idx,
                                device=self.deviceName,
                            ),
                        )
                        callbacks.append(
                            TransformerIdentityAuditCallback(
                                val_dataset=datasets["test"],
                                save_dir=os.path.join(
                                    self.folderResult,
                                    "logs",
                                    str(winMS_max),
                                    "transformer_audit",
                                ),
                            ),
                        )

                if self.params.reduce_lr_on_plateau:
                    reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
                        monitor="val_pos_2d_dist_2d",
                        mode="min",
                        factor=0.8,
                        patience=10,
                        verbose=1,
                        start_from_epoch=20,
                    )
                    callbacks.append(reduce_lr_callback)

                if self.debug:
                    if is_tbcallback:
                        callbacks.append(tb_callbacks)
                    # we need to keep wandb callbacks at the very end to get back previous manual logs
                    callbacks.append(wandb_callback)

                if (
                    found_foundation_transformer and not fine_tune
                ):  # 3. Train for a few "Warmup" epochs
                    alignment_epochs = kwargs.get("alignment_epochs", 3)
                    print("Starting Phase 1: Training mouse-dependent CNN only...")

                    curr_callbacks = [csvLogger[key], schedule]
                    if self.debug:
                        curr_callbacks.append(wandb_callback)

                    curr_es_callback = EarlyStoppingByLossVal(
                        monitor="pos_2d_dist_2d",
                        value=0.1,
                        verbose=1,
                    )

                    if (
                        hasattr(self.spike_encoder, "vq_layers")
                        and len(self.spike_encoder.vq_layers) > 0
                    ):
                        for g, vq_layer in enumerate(self.spike_encoder.vq_layers):
                            if vq_layer.variational:
                                curr_callbacks.append(
                                    KLAnnealingCallback(
                                        target_weight=0.0001,
                                        warmup_epochs=5,
                                        layer=vq_layer,
                                    )
                                )
                            curr_callbacks.append(
                                VQVisualizerCallback(
                                    log_dir=(
                                        os.path.join(self.log_dir, f"vq_{g}")
                                        if self.log_dir is not None
                                        else f"vq_{g}"
                                    )
                                    if is_tbcallback
                                    else None,
                                    layer=vq_layer,
                                )
                            )

                    curr_callbacks.append(curr_es_callback)
                    self.model.fit(
                        datasets["train"],
                        epochs=alignment_epochs,
                        validation_data=datasets["test"],
                        steps_per_epoch=int(steps_per_epoch / 2),
                        callbacks=curr_callbacks,
                    )

                    if transformer_found == "full":
                        print(
                            "Unfreezing the full foundation transformer for further training."
                        )
                        self.full_transformer.trainable = True
                    elif transformer_found == "transformer_only":
                        print(
                            "Unfreezing the transformer-only foundation transformer for further training."
                        )
                        self.transformer_only.trainable = True

                    fine_tune_lr = self.params.learningRates[0] / 2
                    self.model.compile(
                        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
                        loss=self.loss_dict,
                        loss_weights=self.loss_weights,
                        metrics=self.metrics_dict,
                        jit_compile=self.jit_compile,
                    )
                    phase2_scheduler = tf.keras.callbacks.LearningRateScheduler(
                        lambda epoch, lr: self.LRScheduler(
                            lrs=[fine_tune_lr],  # Start lower
                            total_epochs=self.params.nEpochs - alignment_epochs,
                            warmup_epochs=2,  # Short warmup for the new unfrozen weights
                        ).schedule_cosine_warmup(epoch - alignment_epochs, lr)
                    )
                    if earlyStop:
                        monitor_metric = (
                            "val_pos_2d_loss"
                            if "pos_2d" in self.loss_dict
                            else "val_loss"
                        )
                        es_callback = tf.keras.callbacks.EarlyStopping(
                            monitor=monitor_metric,
                            patience=8,
                            min_delta=0.001,
                            mode="min",
                            restore_best_weights=True,
                            start_from_epoch=alignment_epochs + 15,
                        )
                        callbacks.append(es_callback)

                    callbacks = [
                        c
                        for c in callbacks
                        if not isinstance(
                            c,
                            (
                                tf.keras.callbacks.LearningRateScheduler,
                                WandbMetricsLogger,
                            ),
                        )
                    ]
                    callbacks.append(phase2_scheduler)
                    if self.debug:
                        callbacks.append(
                            wandb_callback
                        )  # Ensure wandb callback is last for logging
                    remaining_epochs = self.params.nEpochs - alignment_epochs
                    print(
                        f"Starting Phase 2: Fine-tuning foundation weights at LR={fine_tune_lr} for max {remaining_epochs} epochs with early stopping={earlyStop}..."
                    )
                    if earlyStop:
                        print(
                            f"Early stopping will monitor validation loss with patience of 5 epochs and min_delta of 0.001, starting from epoch {alignment_epochs + 3}."
                        )
                    hist = self.model.fit(
                        datasets["train"],
                        epochs=self.params.nEpochs,
                        initial_epoch=alignment_epochs,
                        callbacks=callbacks,  # Use your existing schedule and ES here
                        validation_data=datasets["test"],
                        steps_per_epoch=int(steps_per_epoch / 2),
                    )

                else:
                    # runs only if loaded = True & fine_tune = True, or loaded = False & found_foundation_transformer = False
                    if loaded and fine_tune:
                        head_warmup_epochs = kwargs.get("head_warmup_epochs", 4)
                        print(
                            f"Stage A ({head_warmup_epochs} epochs): Training spatial/HD readout heads with CNN & Transformer frozen..."
                        )
                        for s_net in self.spikeNets:
                            s_net.trainable = False
                        self.spike_encoder.trainable = False
                        self.transformer_only.trainable = False
                        self.transformer_decoder.trainable = True
                        if hasattr(self, "multi_token_head"):
                            self.multi_token_head.trainable = True
                        for head in self.heads.values():
                            head.trainable = True

                        self.model.compile(
                            optimizer=tf.keras.optimizers.AdamW(
                                learning_rate=self.params.learningRates[0],
                                weight_decay=getattr(self.params, "weight_decay", 1e-4),
                                clipnorm=getattr(self.params, "clipnorm", 1.0),
                            ),
                            loss=self.loss_dict,
                            loss_weights=self.loss_weights,
                            metrics=self.metrics_dict,
                            jit_compile=self.jit_compile,
                        )
                        self.model.fit(
                            datasets["train"],
                            epochs=head_warmup_epochs,
                            validation_data=datasets["test"],
                            steps_per_epoch=int(steps_per_epoch),
                            callbacks=[csvLogger[key]],
                        )

                        # Stage B: Unfreeze EVERYTHING (CNNs + Transformer + Heads) and fine-tune end-to-end
                        print(
                            f"Stage B: Unfreezing full model (including Transformer) at LR={fine_tune_lr}..."
                        )
                        for s_net in self.spikeNets:
                            s_net.trainable = True
                        self.spike_encoder.trainable = True
                        self.transformer_only.trainable = True
                        self.full_transformer.trainable = True

                        self.model.compile(
                            optimizer=tf.keras.optimizers.AdamW(
                                learning_rate=fine_tune_lr,
                                weight_decay=getattr(self.params, "weight_decay", 1e-4),
                                clipnorm=getattr(self.params, "clipnorm", 1.0),
                            ),
                            loss=self.loss_dict,
                            loss_weights=self.loss_weights,
                            metrics=self.metrics_dict,
                            jit_compile=self.jit_compile,
                        )
                    if (
                        hasattr(self.spike_encoder, "vq_layers")
                        and len(self.spike_encoder.vq_layers) > 0
                    ):
                        for g, vq_layer in enumerate(self.spike_encoder.vq_layers):
                            if vq_layer.variational:
                                callbacks.append(
                                    KLAnnealingCallback(
                                        target_weight=0.0001,
                                        warmup_epochs=5,
                                        layer=vq_layer,
                                    )
                                )

                            callbacks.append(
                                VQVisualizerCallback(
                                    log_dir=(
                                        os.path.join(self.log_dir, f"vq_{g}")
                                        if self.log_dir is not None
                                        else f"vq_{g}"
                                    )
                                    if is_tbcallback
                                    else None,
                                    layer=vq_layer,
                                )
                            )
                    if earlyStop:
                        callbacks.append(
                            es_callback
                        )  # if not using foundation transformer, we can start early stopping from the beginning

                    hist = self.model.fit(
                        datasets["train"],
                        epochs=self.params.nEpochs,
                        callbacks=callbacks,  # , tb_callback,cp_callback
                        validation_data=datasets["test"],
                        steps_per_epoch=int(steps_per_epoch),
                    )
                self.trainLosses[key] = np.transpose(
                    np.stack(
                        [
                            hist.history["loss"],  # tf_op_layer_lossOfManifold
                        ]
                    )
                )  # tf_op_layer_lossOfLossPredictor_loss
                try:
                    valLosses = np.transpose(
                        np.stack(
                            [
                                hist.history[
                                    "val_pos_2d_dist_2d"
                                ],  # tf_op_layer_lossOfManifold
                            ]
                        )
                    )
                except KeyError:
                    valLosses = []
                self.losses_fig(
                    self.trainLosses[key],
                    os.path.join(self.folderModels, str(winMS_max)),
                    valLosses=valLosses,
                )
                self.save_models(int(winMS_max))
                if self.debug:
                    # wandb.tensorboard.unpatch()
                    run.finish()

    def save_models(self, winMS_max: int):
        self.model.save_weights(
            os.path.join(
                self.folderModels,
                str(winMS_max),
                "savedModels",
                "full_cp.weights.h5",
            ),
        )
        try:
            self.model.save(
                os.path.join(
                    self.folderModels,
                    str(winMS_max),
                    "savedModels",
                    "full_model.keras",
                )
            )
        except Exception as e:
            print("Could not save the full model:", e)

        try:
            # Run the cross-subject greedy soup (backbone + dense layers)
            self.interpolate_target_weights(winMS_max, alpha=0.5)

            base_path = os.path.join(
                Path(self.projectPath.folder).parent,
                "foundation_transformer",
                str(self.max_nb_spikes),
            )
            os.makedirs(base_path, exist_ok=True)

            # Save the souped backbone
            self.transformer_only.save(os.path.join(base_path, "transformer.keras"))
            self.transformer_only.save_weights(
                os.path.join(base_path, "transformer.weights.h5")
            )

            # Save the souped full model
            self.full_transformer.save(
                os.path.join(base_path, f"{self.target.lower()}_transformer.keras")
            )
            self.full_transformer.save_weights(
                os.path.join(base_path, f"{self.target.lower()}_transformer.weights.h5")
            )

        except Exception as e:
            print("Could not complete cross-subject foundation pipeline: ", e)

        try:
            self.interpolate_spike_nets_weights(alpha=0.5)
            for i, spike_net in enumerate(self.spikeNets):
                num_channels = self.params.nChannelsPerGroup[i]
                weights = spike_net.get_weights()
                with open(
                    os.path.join(
                        Path(self.projectPath.folder).parent,
                        "foundation_transformer",
                        f"spike_net_nCh{num_channels}.weights.pkl",
                    ),
                    "wb",
                ) as f:
                    pickle.dump(weights, f)

            print("✅ Successfully saved the spike nets after interpolation.")
        except Exception as e:
            print("Could not save the spike nets: ", e)

    def interpolate_target_weights(self, winMS_max, alpha=0.5):
        """
        Directly interpolates weights across subjects for the same target profile.
        Blends the entire full_transformer and updates transformer_only layer-by-layer.
        """
        target_master_path = os.path.join(
            Path(self.projectPath.folder).parent,
            "foundation_transformer",
            str(self.max_nb_spikes),
            f"target_{self.target.lower()}_master.keras",
        )

        # 1. Get weights from the currently trained subject model (Backbone + Dense Heads)
        current_weights = self.full_transformer.get_weights()

        if os.path.exists(target_master_path):
            print(
                f"--- Found target master baseline. Interpolating weights with alpha={alpha} ---"
            )

            historical_model = tf.keras.models.load_model(
                target_master_path, compile=False
            )
            historical_weights = historical_model.get_weights()

            interpolated_weights = [
                alpha * h_w + (1.0 - alpha) * c_w
                for h_w, c_w in zip(historical_weights, current_weights)
            ]

            # 2. Update the live full_transformer with the interpolated weights
            self.full_transformer.set_weights(interpolated_weights)

            # 3. Synchronize the standalone transformer_only view layer-by-layer
            print("--- Synchronizing transformer_only leaf layers by name... ---")
            layers_updated = 0

            for sub_layer in self.transformer_only.layers:
                if hasattr(sub_layer, "layers"):
                    for nested_layer in sub_layer.layers:
                        layer_name = nested_layer.name
                        try:
                            source_layer = self.full_transformer.get_layer(layer_name)
                        except ValueError:
                            try:
                                source_layer = self.full_transformer.get_layer(
                                    "transformer_encoder"
                                ).get_layer(layer_name)
                            except ValueError:
                                warnings.warn(
                                    f"Could not synchronize nested layer {layer_name}. Skipping."
                                )
                                continue
                        if source_layer.get_weights():
                            nested_layer.set_weights(source_layer.get_weights())
                            layers_updated += 1
                else:
                    try:
                        source_layer = self.full_transformer.get_layer(sub_layer.name)
                        if source_layer.get_weights():
                            sub_layer.set_weights(source_layer.get_weights())
                            layers_updated += 1
                    except (ValueError, AttributeError):
                        continue

            print(
                f"--- Successfully synchronized {layers_updated} leaf layers to transformer_only ---"
            )
            print(
                "--- Target weights successfully interpolated across both models! ---"
            )

        else:
            print(
                f"--- No master found for target '{self.target}'. Creating baseline from current subject. ---"
            )

        # Save the updated blend as the master file for the next subject iteration
        os.makedirs(os.path.dirname(target_master_path), exist_ok=True)
        self.full_transformer.save(target_master_path)

    def interpolate_spike_nets_weights(self, alpha=0.5):
        """
        Directly interpolates weights across subjects for the spike networks.
        Blends current weights with historical pickle baselines layer-by-layer.
        """
        print("--- Starting Spike Networks Weight Interpolation ---")

        for i, spike_net in enumerate(self.spikeNets):
            num_channels = self.params.nChannelsPerGroup[i]

            # Define path to the historical master file for this specific channel size
            spike_master_path = os.path.join(
                Path(self.projectPath.folder).parent,
                "foundation_transformer",
                f"spike_net_nCh{num_channels}_master.weights.pkl",
            )

            # 1. Get the newly trained weights from the active live spike network
            current_weights = spike_net.get_weights()

            if os.path.exists(spike_master_path):
                try:
                    # Load historical master weight list
                    with open(spike_master_path, "rb") as f:
                        historical_weights = pickle.load(f)

                    # Perform linear interpolation array-by-array
                    interpolated_weights = []
                    for h_w, c_w in zip(historical_weights, current_weights):
                        # W_new = alpha * W_historical + (1 - alpha) * W_current
                        interp_w = alpha * h_w + (1.0 - alpha) * c_w
                        interpolated_weights.append(interp_w)

                    # 2. Update the live spike network with the blended weights
                    spike_net.set_weights(interpolated_weights)
                    print(
                        f"✅ Successfully interpolated weights for spike_net (nCh: {num_channels})"
                    )

                except Exception as e:
                    print(
                        f"⚠️ Failed to interpolate spike_net (nCh: {num_channels}): {e}"
                    )
                    print("Keeping current subject weights as fallback.")
            else:
                print(
                    f"--- No master found for spike_net nCh {num_channels}. Creating baseline from current subject. ---"
                )

            # 3. Overwrite/Save the updated blend as the master file for the next subject iteration
            os.makedirs(os.path.dirname(spike_master_path), exist_ok=True)
            try:
                # We save the updated (potentially blended) weights back to disk
                with open(spike_master_path, "wb") as f:
                    pickle.dump(spike_net.get_weights(), f)
            except Exception as e:
                print(
                    f"⚠️ Could not update master pickle file for spike_net nCh {num_channels}: {e}"
                )

    def compute_normalization_stats(self, dataset, winMS, max_samples=15000):
        """
        Compute mean and std for each channel of each group in the dataset.
        Uses a subset of the dataset to estimate statistics.

        Handles both batched (Batch, Spikes, Channels, Time) and unbatched
        (Spikes, Channels, Time) spike tensors.
        """
        print("Computing normalization statistics...")

        # Initialize accumulators for all groups
        accumulators = {}
        for g in range(self.params.nGroups):
            if g < len(self.params.nChannelsPerGroup):
                n_ch = self.params.nChannelsPerGroup[g]
                accumulators[g] = {
                    "sum_x": np.zeros(n_ch, dtype=np.float64),
                    "sum_sq_x": np.zeros(n_ch, dtype=np.float64),
                    "total_count": 0,
                }

        processed_samples = 0
        max_observed_global_spikes = 0

        # Iterate over the dataset (may be batched or unbatched)
        for input, target in dataset:
            if processed_samples >= max_samples:
                break

            # Determine whether this element is batched.
            # Group tensors are rank 4 when batched: (B, S, C, T)
            # and rank 3 when unbatched: (S, C, T).
            first_group_tensor = None
            for g in range(self.params.nGroups):
                g_key = f"group{g}"
                if g_key in input:
                    first_group_tensor = input[g_key]
                    break

            if first_group_tensor is None:
                batch_size_curr = 1
            elif len(first_group_tensor.shape) == 4:
                batch_size_curr = int(tf.shape(first_group_tensor)[0].numpy())
            else:
                batch_size_curr = 1
            processed_samples += batch_size_curr

            if "length" in input:
                batch_max = int(tf.reduce_max(input["length"]).numpy())
                if batch_max > max_observed_global_spikes:
                    max_observed_global_spikes = batch_max
            else:
                if "groups" in input:
                    # Look at the 'groups' matrix where valid data >= 0 and padding is -1
                    is_valid_slot = tf.not_equal(input["groups"], -1)
                    per_sample_counts = tf.reduce_sum(
                        tf.cast(is_valid_slot, tf.int32), axis=-1
                    )
                    batch_max = int(tf.reduce_max(per_sample_counts).numpy())
                    if batch_max > max_observed_global_spikes:
                        max_observed_global_spikes = batch_max

            # Process all groups for the current batch
            for g in range(self.params.nGroups):
                g_key = f"group{g}"
                if g_key not in input or g not in accumulators:
                    continue

                acc = accumulators[g]
                n_ch = self.params.nChannelsPerGroup[g]

                # Data shape can be:
                #   - Batched: (Batch, Spikes, Channels, Time)
                #   - Unbatched: (Spikes, Channels, Time)
                data = input[g_key]
                data_rank = len(data.shape)

                # Identify valid spikes (not padding; non-zero spike waveform)
                # A spike is valid if any of its channel-time values is non-zero
                if data_rank == 4:
                    # Batched: reduce over channels and time dims [2, 3]
                    is_valid = tf.reduce_any(tf.not_equal(data, 0.0), axis=[2, 3])
                elif data_rank == 3:
                    # Unbatched: reduce over channels and time dims [1, 2]
                    is_valid = tf.reduce_any(tf.not_equal(data, 0.0), axis=[1, 2])
                    # Add batch dimension to match batched path
                    is_valid = tf.expand_dims(is_valid, axis=0)
                    data = tf.expand_dims(data, axis=0)
                else:
                    print(
                        f"Warning: Unexpected data rank {data_rank} for group {g_key}. Expected 3 or 4."
                    )
                    continue

                # Apply mask to flat valid spikes
                # data shape: (B, S, C, T)
                # boolean_mask(data, is_valid) -> (TotalValidSpikesInBatch, C, T)
                valid_data = tf.boolean_mask(data, is_valid)

                if kops.shape(valid_data)[0] == 0:
                    continue

                # Compute sums
                # We aggregate over TotalValidSpikes and Time(T)
                # valid_data shape: (N, C, T). Transpose to (N, T, C). Reshape to (N*T, C)
                flat_data = tf.reshape(tf.transpose(valid_data, [0, 2, 1]), [-1, n_ch])
                flat_data_f64 = tf.cast(flat_data, tf.float64)

                # Number of samples contributing to stats for this input
                input_count = tf.cast(tf.shape(flat_data)[0], tf.int64)

                # Sum over the first dimension (accumulated samples)
                acc["sum_x"] += tf.reduce_sum(flat_data_f64, axis=0).numpy()
                acc["sum_sq_x"] += tf.reduce_sum(
                    tf.square(flat_data_f64), axis=0
                ).numpy()
                acc["total_count"] += input_count.numpy()

        means = []
        stds = []

        for g in range(self.params.nGroups):
            if g not in accumulators:
                n_ch = (
                    self.params.nChannelsPerGroup[g]
                    if g < len(self.params.nChannelsPerGroup)
                    else 1
                )
                means.append(np.zeros(n_ch, dtype=np.float32))
                stds.append(np.ones(n_ch, dtype=np.float32))
                continue

            acc = accumulators[g]
            if acc["total_count"] > 0:
                mean = acc["sum_x"] / acc["total_count"]
                variance = (acc["sum_sq_x"] / acc["total_count"]) - (mean**2)
                # Avoid negative variance due to floating point errors
                variance = np.maximum(variance, 1e-8)
                std = np.sqrt(variance)

                means.append(mean.astype(np.float32))
                stds.append(std.astype(np.float32))
            else:
                print(f"Warning: No valid data found for group {g}")
                n_ch = self.params.nChannelsPerGroup[g]
                means.append(np.zeros(n_ch, dtype=np.float32))
                stds.append(np.ones(n_ch, dtype=np.float32))

        # Save back the empirical ceiling straight to your parameter space
        print(
            f"✓ Empirical max spikes detected in subset scan: {max_observed_global_spikes} while current max number spikes is set to {self.max_nb_spikes}"
        )
        self.empirical_max_spikes = max_observed_global_spikes

        max_spikes_csv = os.path.join(
            Path(self.projectPath.folder).parent,
            f"max_spikes_{winMS}.csv",
        )
        # add this to the CSV file for future reference
        # 3 columns : name of projectPath.folder, empirical max spikes, and number of groups
        with open(max_spikes_csv, "a") as f:
            f.write(
                f"{os.path.basename(os.path.normpath(self.projectPath.folder))},{max_observed_global_spikes},{self.params.nGroups}\n"
            )

        return means, stds, max_observed_global_spikes

    def _dataset_loading_pipeline(
        self,
        filename: str,
        windowSizeMS: int,
        behaviorData: Dict,
        totMask,
        augmentation_config: Optional[NeuralDataAugmentation] = None,
        is_sleep: bool = False,
        **kwargs,
    ) -> Tuple[Dict[str, tf.data.Dataset], Optional[Dict[str, np.ndarray]]]:
        """
        Create the dataset loading pipeline. It includes parsing, filtering, batching, data augmentation and prefetching. If oversampling resampling is enabled, it is also applied here and returns the counts for each position bin.

        Parameters
        ----------
        filename : str
            The name of the TFRecord file containing the dataset.
        windowSizeMS : int
            The size of the window in milliseconds.
        behaviorData : dict
            Dictionary containing behavioral data such as positions and times.
        totMask : dict or list
            Mask to filter the dataset based on speed and epochs.
        augmentation_config : NeuralDataAugmentation, Optional
            Configuration for data augmentation.
        **kwargs : dict, Optional
            Additional parameters such as onTheFlyCorrection, shuffle, batch_size, inference_mode, extract_spikes_counts, normalize_in_pipeline, oversampling_resampling, num_augmentations, keep_original, random_spiking.

        Returns
        -------
        datasets : dict
            Dictionary containing the training and testing datasets.
        counts : dict of np.ndarray or None
            Dict of arrays containing counts for oversampling resampling, or None if not applicable.
        """
        onTheFlyCorrection = kwargs.get("onTheFlyCorrection", False)
        shuffle = kwargs.get("shuffle", True)
        random_spiking = kwargs.get("random_spiking", False)
        batch_size = kwargs.get("batch_size", self.params.batch_size)
        speedMask = kwargs.get("speedMask", None)
        inference_mode = kwargs.get("inference_mode", False)
        is_interleaving_subdataset = kwargs.get("is_interleaving_subdataset", False)
        normalize_in_pipeline = kwargs.get(
            "normalize_in_pipeline", self.preprocess_normalization
        )
        timeSleepStart = kwargs.pop("timeSleepStart", None)
        timeSleepStop = kwargs.pop("timeSleepEnd", None)

        if is_sleep and not isinstance(totMask, dict):
            timeSleepStart_frombehav = (
                np.array(behaviorData["positionTime"])
                .flatten()[totMask.flatten()]
                .min()
            )
            timeSleepStop_frombehav = (
                np.array(behaviorData["positionTime"])
                .flatten()[totMask.flatten()]
                .max()
            )

            if timeSleepStart is not None and timeSleepStop is not None:
                assert np.isclose(timeSleepStart, timeSleepStart_frombehav), (
                    f"Provided timeSleepStart {timeSleepStart} does not match "
                    f"behavioral data min time {timeSleepStart_frombehav}"
                )
                assert np.isclose(timeSleepStop, timeSleepStop_frombehav), (
                    f"Provided timeSleepStop {timeSleepStop} does not match "
                    f"timeSleepStart_frombehav {timeSleepStop_frombehav}"
                )
            else:
                timeSleepStart = timeSleepStart_frombehav
                timeSleepStop = timeSleepStop_frombehav

        if inference_mode and shuffle:
            warnings.warn(
                "Shuffle should be set to False in inference mode to ensure deterministic outputs."
            )

        # Create datasets
        if not isinstance(totMask, dict):
            # it means we have just one set of keys
            totMask_backup = totMask.copy()
            totMask = (
                {"test": totMask_backup}
                if inference_mode
                else {"train": totMask_backup}
            )
        if speedMask is not None and not isinstance(speedMask, dict):
            # it means we have just one set of keys
            speedMask_backup = speedMask.copy()
            speedMask = (
                {"test": speedMask_backup}
                if inference_mode
                else {"train": speedMask_backup}
            )

        def get_mask_filter(totMask_for_key):
            mask_tensor = tf.constant(totMask_for_key, dtype=tf.float32)

            @tf.function
            def filter_by_pos_index(x):
                # return tf.equal(table.lookup(x["pos_index"]), 1.0)
                pos_index = x["pos_index"]
                return tf.equal(tf.gather(mask_tensor, pos_index), 1.0)

            return filter_by_pos_index

        def get_time_filter(time_start, time_stop):
            time_start = tf.constant(time_start, dtype=tf.float32)
            time_stop = tf.constant(time_stop, dtype=tf.float32)

            @tf.function
            def filter_by_time(x):
                time = x["time"]
                return tf.logical_and(
                    tf.greater_equal(time, time_start), tf.less_equal(time, time_stop)
                )

            return filter_by_time

        def filter_nan_pos(x):
            pos_data = x["pos"]

            return tf.math.logical_not(tf.math.is_nan(tf.math.reduce_sum(pos_data)))

        @tf.function
        def _parse_function(*vals):
            with nnUtils.get_device_context(self.deviceName):
                return nnUtils.parse_serialized_spike(self.featDesc, *vals)

        @tf.function
        def map_outputs(vals):
            # Move 'pos' and 'pos_k' to targets, rest stay in inputs
            inputs_dict = {
                k: v
                for k, v in vals.items()
                if k not in ["pos", "pos_k"] and not k.startswith("__")
            }

            targets_dict = {}
            for name, spec in self.target_structure.items():
                start_idx, end_idx = spec["slice"]
                if name == "pos_2d" and self.use_multi_token:
                    targets_dict[name] = vals["pos_k"][
                        ..., start_idx:end_idx
                    ]  # Shape: (Batch, K, 2)
                else:
                    targets_dict[name] = vals["pos"][
                        ..., start_idx:end_idx
                    ]  # Shape: (Batch, 2)

            # Ensure contrastive and CNN heads strictly get (Batch, 2)
            if "latent_contrastive" in self.outNames:
                targets_dict["latent_contrastive"] = vals["pos"]

            if any(["outputCNN" in name for name in self.outNames]):
                for g in range(self.params.nGroups):
                    targets_dict[f"outputCNN{g if g > 0 else ''}"] = vals["pos"]

            if getattr(self.params, "use_vq_bottleneck", False) and getattr(
                self.params, "use_waveform_autoencoder", False
            ):
                targets_dict["spike_reconstruction"] = tf.zeros([1], dtype=tf.float32)

            return (inputs_dict, targets_dict)

        def create_indices(vals):
            return self.create_indices(vals, shuffle=random_spiking)

        def _resolve_tfrec_path(
            base_filename: str, subset_key: Optional[str] = None
        ) -> str:
            data_dir = self.projectPath.dataPath
            if subset_key:
                root, ext = os.path.splitext(base_filename)
                subset_candidate = os.path.join(data_dir, f"{root}_{subset_key}{ext}")
                if os.path.exists(subset_candidate):
                    return subset_candidate
            return os.path.join(data_dir, base_filename)

        default_tfrec_path = _resolve_tfrec_path(filename)
        if not os.path.exists(default_tfrec_path):
            # Check if at least one subset file exists (e.g. when only train or test was built)
            root, ext = os.path.splitext(filename)
            has_any_subset = any(
                os.path.exists(
                    os.path.join(self.projectPath.dataPath, f"{root}_{k}{ext}")
                )
                for k in ("train", "test")
            )
            if not has_any_subset:
                raise FileNotFoundError(
                    f"TFRecord file {filename} not found in {self.projectPath.dataPath}"
                )

        pos_array = tf.cast(behaviorData["Positions"].copy(), dtype=tf.float32)
        out_dim = pos_array.shape[1]

        if not is_sleep:
            if onTheFlyCorrection:
                # Extract valid position rows (no NaN)
                valid_rows = tf.math.logical_not(
                    tf.math.reduce_any(tf.math.is_nan(pos_array), axis=1)
                )
                valid_positions = tf.boolean_mask(pos_array[:, :2], valid_rows)
                maxPos = tf.reduce_max(valid_positions)

                # Scale only position columns; keep any other columns unchanged
                pos_array[:, :2] = (
                    pos_array[:, :2] / maxPos
                )  # Scale only first 2 columns
                print(f"Scaling position columns by max value {maxPos:.4f}")

            total_elements = tf.shape(pos_array)[0] * out_dim
            flat_indices = tf.range(tf.cast(total_elements, tf.int64), dtype=tf.int64)

            # 2. Flatten the position array completely to a 1D vector of shape
            flat_pos_values = tf.reshape(pos_array, [-1])

            # 3. Initialize the StaticHashTable with matching 1D constraints
            pos_initializer = tf.lookup.KeyValueTensorInitializer(
                flat_indices, flat_pos_values
            )
            pos_table = tf.lookup.StaticHashTable(
                pos_initializer,
                default_value=-1.0,  # Simple scalar fallback flag
            )

        ndataset = tf.data.TFRecordDataset(
            os.path.join(self.projectPath.dataPath, filename),
            buffer_size=512 * 1024 * 1024,  # 512MB read buffer
            num_parallel_reads=4,
        )

        if shuffle:
            print("Shuffling the dataset")
            ndataset = ndataset.shuffle(
                100000
            )  # move shuffle before parsing for better randomness, we can afford a bigger buffer because we are not yet in the batched stage

        # --- MULTI-TOKEN TRAJECTORY SETUP ---
        if self.use_multi_token:
            k_steps = kwargs.get("k_steps", self.k_steps)
            k_frame_spacing = getattr(
                self.params,
                "k_frame_spacing",
                nnUtils.get_k_steps_params(windowSizeMS)[1],
            )
            print(
                f"Multi Token mode is ON. Will look up {k_steps} steps with spacing {k_frame_spacing} frames."
            )

            half_k = k_steps // 2
            frame_offsets = (
                tf.range(-half_k, k_steps - half_k, dtype=tf.int64) * k_frame_spacing
            )

            print(
                f"Multi Token mode is ON. Will look up {k_steps} steps with spacing {k_frame_spacing} frames."
            )

        @tf.function
        def hash_import_pos(vals):
            updated_vals = dict(vals)
            center_idx = tf.cast(vals["pos_index"], tf.int64)

            # --- 1. MULTI-TOKEN (K-Steps) LOOKUP ---
            if self.use_multi_token:
                # Calculate absolute indices for the K steps
                target_indices = center_idx + frame_offsets

                # Clip to valid table range to avoid out-of-bounds crashes
                max_valid_idx = tf.cast(tf.shape(pos_array)[0] - 1, tf.int64)
                target_indices = tf.clip_by_value(target_indices, 0, max_valid_idx)

                # Expand to 1D lookup array for the flattened pos_table
                k_indices_expanded = tf.expand_dims(
                    target_indices * out_dim, axis=1
                )  # (K, 1)
                dim_offsets = tf.range(out_dim, dtype=tf.int64)  # (out_dim,)
                lookup_indices_flat = tf.reshape(
                    k_indices_expanded + dim_offsets, [-1]
                )  # (K * out_dim,)

                looked_up_flat = pos_table.lookup(lookup_indices_flat)
                looked_up_k = tf.reshape(
                    looked_up_flat, [k_steps, out_dim]
                )  # (K, out_dim)

                # Verify if any data point was completely missing (-1.0 fallback)
                is_missing_k = tf.math.reduce_any(tf.math.equal(looked_up_k, -1.0))

                # Write to dict
                updated_vals["pos_k"] = tf.cond(
                    is_missing_k,
                    lambda: tf.zeros([k_steps, out_dim], dtype=tf.float32),
                    lambda: looked_up_k,
                )

            # --- 2. SINGLE-TOKEN LOOKUP ---
            start_idx = center_idx * out_dim
            looked_up_indices_single = start_idx + tf.range(out_dim, dtype=tf.int64)
            looked_up_single = pos_table.lookup(looked_up_indices_single)

            is_missing_single = tf.math.reduce_all(
                tf.math.equal(looked_up_single, -1.0)
            )
            updated_vals["pos"] = tf.cond(
                is_missing_single,
                lambda: tf.zeros([out_dim], dtype=tf.float32),
                lambda: looked_up_single,
            )

            return updated_vals

        @tf.function
        def remove_pos(vals):
            updated_vals = dict(vals)
            updated_vals["pos"] = tf.zeros([out_dim], dtype=tf.float32)
            if self.use_multi_token:
                updated_vals["pos_k"] = tf.zeros([k_steps, out_dim], dtype=tf.float32)
            return updated_vals

        def parse_serialized_sequence(vals):
            return nnUtils.parse_serialized_sequence(
                self.params,
                vals,
                count_spikes=kwargs.get("extract_spikes_counts", False),
                # sorted_indices = #TODO: at some point
                max_spikes=self.max_nb_spikes,
                max_spikes_per_group=self.max_spikes_per_group,
            )

            # Parse the record into tensors - simply attribute a name to every tensor from featDesc

        # --- FUSED MAP 1: Parse and Position Lookup ---
        @tf.function
        def fused_parse_and_lookup(example_proto):
            # 1. Parse from binary
            parsed = _parse_function(example_proto)
            # 2. Add spatial coordinates (if required)
            if not is_sleep:
                return hash_import_pos(parsed)
            else:
                return remove_pos(parsed)

        ndataset = ndataset.map(fused_parse_and_lookup, num_parallel_calls=4)

        datasets = {}
        counts = {}

        for key in totMask.keys():
            if not is_sleep:
                filter_op = get_mask_filter(totMask[key])
            else:
                filter_op = get_time_filter(timeSleepStart, timeSleepStop)

            subset_path = _resolve_tfrec_path(filename, subset_key=key)
            if os.path.exists(subset_path) and os.path.abspath(
                subset_path
            ) != os.path.abspath(default_tfrec_path):
                sub_ds = tf.data.TFRecordDataset(
                    subset_path,
                    buffer_size=512 * 1024 * 1024,
                    num_parallel_reads=4,
                )
                if shuffle and not inference_mode:
                    sub_ds = sub_ds.shuffle(100000)
                sub_ds = sub_ds.map(fused_parse_and_lookup, num_parallel_calls=4)
            else:
                sub_ds = ndataset

            # Apply filters
            if not is_sleep:
                filter_op = get_mask_filter(totMask[key])
            else:
                filter_op = get_time_filter(timeSleepStart, timeSleepStop)

            dataset = sub_ds.filter(filter_op)

            if not is_sleep and not inference_mode:
                dataset = dataset.filter(filter_nan_pos)

            # --- NEW FUSED MAP 2: DENSIFY BEFORE OVERSAMPLING ---
            # We must convert SparseTensors to Dense Tensors before calling tf.repeat
            @tf.function
            def densify_and_index(vals):
                # 1. Densify sparse arrays (pads with 0s to make fixed shapes)
                densified = parse_serialized_sequence(vals)
                # 2. Generate local tracking indices
                indexed = create_indices(densified)
                return indexed

            dataset = dataset.map(densify_and_index, num_parallel_calls=4)

            # Apply Oversampling (calls the fast vectorized version)
            count_before = None
            if (
                self.params.OversamplingResampling
                and key == "train"
                and kwargs.get("oversampling_resampling", True)
                and not inference_mode
            ):
                two_d_pos = behaviorData.get("old_positions", behaviorData["Positions"])

                if "lin" in self.target.lower():
                    dataset = dataset.map(nnUtils.import_true_pos(two_d_pos))

                # This will now work perfectly because all tensors are DENSE
                dataset, count_before, count_after = (
                    self._apply_oversampling_resampling(
                        dataset, windowSizeMS=windowSizeMS, shuffle=shuffle
                    )
                )

                if "lin" in self.target.lower():
                    dataset = dataset.map(nnUtils.import_true_pos(pos_array))

            # --- NEW FUSED MAP 3: STANDARDIZE ---
            @tf.function
            @tf.autograph.experimental.do_not_convert
            def map_standardize(vals):
                return nnUtils.standardize_group_tensors(
                    vals,
                    normalization_stats=self.normalization_stats,
                    params=self.params,
                )

            if normalize_in_pipeline:
                if self.normalization_stats is not None:
                    print(
                        f"Normalizing the {key} dataset in the pipeline with pre-computed stats"
                    )
                    dataset = dataset.map(map_standardize, num_parallel_calls=4)
                else:
                    try:
                        norm_filename = os.path.join(
                            self.folderResult,
                            str(windowSizeMS),
                            "normalization_stats.pkl",
                        )
                        with open(norm_filename, "rb") as f:
                            self.normalization_stats = pickle.load(f)
                        print(
                            f"Normalizing the {key} dataset in the pipeline with pre-computed stats"
                        )
                        dataset = dataset.map(map_standardize, num_parallel_calls=4)
                    except Exception as e:
                        print(
                            f"Could not load normalization stats from {norm_filename}: {e}"
                        )
                        raise ValueError(
                            "Normalization stats are not computed. Please compute them before enabling normalization in the pipeline."
                        )

            dataset = dataset.prefetch(tf.data.AUTOTUNE)

            # 7. Optimized Detailed Parsing / Augmentation
            is_aug_active = (
                self.params.dataAugmentation
                and kwargs.get("enable_augmentation", True)
                and augmentation_config is not None
                and key != "test"
                and not inference_mode
            )
            selective_oversampled_aug = (
                is_aug_active
                and self.params.OversamplingResampling
                and kwargs.get("oversampling_resampling", True)
                and kwargs.get("augment_only_oversampled", False)
                and key == "train"
                and not inference_mode
            )

            if selective_oversampled_aug:
                print(
                    "Applying data augmentation only to oversampled duplicate copies in train dataset"
                )
                aug_config_kwargs = kwargs.copy()
                aug_config_kwargs["channel_dropout_rate"] = 0.1
                aug_config_kwargs["spike_dropout_rate"] = 0.15

                oversampling_augmentation_config = NeuralDataAugmentation(
                    device=self.deviceName, **aug_config_kwargs
                )

                @tf.function
                @tf.autograph.experimental.do_not_convert
                def maybe_augment_oversampled(vals):
                    was_oversampled = tf.cast(
                        vals.get("__oversampled_copy", tf.constant(False)), tf.bool
                    )

                    clean_vals = {
                        k: v
                        for k, v in vals.items()
                        if k not in ["__oversampled_copy", "__rep_factor"]
                    }

                    def _augment_path():
                        augmented_dict = nnUtils.apply_single_group_augmentation(
                            clean_vals,
                            self.params,
                            oversampling_augmentation_config,
                            num_augs=1,
                        )
                        return augmented_dict

                    def _standard_path():
                        batched_clean = tf.nest.map_structure(
                            lambda x: tf.expand_dims(x, axis=0), clean_vals
                        )
                        return batched_clean

                    return tf.cond(was_oversampled, _augment_path, _standard_path)

                dataset = dataset.map(maybe_augment_oversampled, num_parallel_calls=4)
                dataset = (
                    dataset.unbatch()
                )  # Flatten the dataset back to individual examples after augmentation
                dataset = dataset.shuffle(
                    15000, reshuffle_each_iteration=True
                )  # reshuffle such that oversampled augmented examples are mixed with original examples
            elif is_aug_active:
                optimized_fn = self.create_optimized_parse_function(
                    augmentation=is_aug_active,
                    augmentation_config=augmentation_config if is_aug_active else None,
                    count_spikes=kwargs.get("extract_spikes_counts", False),
                )
                print(f"Applying data augmentation to {key} dataset")
                dataset = dataset.map(optimized_fn, num_parallel_calls=4)
                dataset = dataset.unbatch()
                dataset = dataset.shuffle(
                    500
                )  # Shuffle after interleaving to mix augmented samples

            # Save the dataset state here: Unbatched, Unrepeated, Contains 'pos'
            save_parsed_tfrec = kwargs.get("save_parsed_tfrec", None)
            save_parsed_parquet = kwargs.get("save_parsed_parquet", None)
            useSpeedMask = kwargs.get(
                "useSpeedMask", kwargs.get("useSpeedFilter", False)
            )
            should_save = not useSpeedMask

            if should_save:
                if save_parsed_tfrec is not None:
                    path = f"{save_parsed_tfrec}_{key}.tfrec"
                    print(f"Saving {key} dataset to {path} (Pre-batching)...")
                    self._save_single_dataset_to_tfrec(dataset, path)
                if save_parsed_parquet is not None:
                    path = f"{save_parsed_parquet}_{key}.parquet"
                    print(f"Saving {key} dataset to {path} (Pre-batching)...")
                    self._save_single_dataset_to_parquet(dataset, path)

            if not is_interleaving_subdataset and (
                batch_size is not None and batch_size > 1
            ):
                print("Batching the dataset with batch size:", batch_size)
                dataset = dataset.batch(batch_size, drop_remainder=True)
                dataset = dataset.prefetch(4)

            # We then reorganize the dataset so that it provides (inputsDict,outputsDict) tuple
            dataset = dataset.map(map_outputs, num_parallel_calls=4)

            if key != "test" and not is_interleaving_subdataset:
                # handle dataset ran out of data by repeating it
                dataset = dataset.repeat()

            options = self._get_dataset_options()
            dataset = dataset.with_options(options).prefetch(4)

            datasets[key] = dataset
            counts[key] = (
                count_before
                if self.params.OversamplingResampling and key == "train"
                else None
            )

        # Save parsed datasets to new TFRecord files if requested
        save_parsed_tfrec = kwargs.get("save_parsed_tfrec", None)
        save_parsed_parquet = kwargs.get("save_parsed_parquet", None)

        # The user mentioned useSpeedMask, but the code often uses useSpeedFilter.
        # We handle both, defaulting to the condition that saving only happens when speed masking is NOT applied during loading (i.e. we want the "raw" but cropped data).
        useSpeedMask = kwargs.get("useSpeedMask", kwargs.get("useSpeedFilter", False))
        should_save = not useSpeedMask

        if save_parsed_tfrec is not None:
            if should_save:
                print(
                    f"Saving parsed datasets to TFRecord files with base path: {save_parsed_tfrec}"
                )
                self._save_datasets_to_tfrec(datasets, save_parsed_tfrec)
            else:
                print(
                    f"Skipping TFRecord saving because speed masking is active (useSpeedMask/Filter={useSpeedMask})"
                )

        if save_parsed_parquet is not None:
            if should_save:
                print(
                    f"Saving parsed datasets to Parquet files with base path: {save_parsed_parquet}"
                )
                self._save_datasets_to_parquet(datasets, save_parsed_parquet)
            else:
                print(
                    f"Skipping Parquet saving because speed masking is active (useSpeedMask/Filter={useSpeedMask})"
                )

        return datasets, counts if self.params.OversamplingResampling else None

    def _get_padding_shapes_values(self, extract_spikes_counts=False):
        # Pad and Batch logic
        padded_shapes = {
            "pos_index": [],
            "pos": [self.params.dimOutput],
            "length": [],
            "groups": [self.max_nb_spikes],
            "time": [],
            "time_behavior": [],
            "indexInDat": [self.max_nb_spikes],
            "max_spikes": [],
        }
        padding_values = {
            "pos_index": tf.constant(-1, dtype=tf.int64),
            "pos": tf.constant(-1.0, dtype=tf.float64),
            "length": tf.constant(-1, dtype=tf.int64),
            "groups": tf.constant(-1, dtype=tf.int64),
            "time": tf.constant(-1.0, dtype=tf.float32),
            "time_behavior": tf.constant(-1.0, dtype=tf.float32),
            "indexInDat": tf.constant(-1, dtype=tf.int64),
            "max_spikes": tf.constant(-1, dtype=tf.int32),
        }
        if extract_spikes_counts:
            for g in range(self.params.nGroups):
                padded_shapes[f"group{g}_spikes_count"] = []
                padding_values[f"group{g}_spikes_count"] = tf.constant(
                    0, dtype=tf.int32
                )

        for g in range(self.params.nGroups):
            padded_shapes[f"group{g}"] = [
                self.max_spikes_per_group,  # spikes
                self.params.nChannelsPerGroup[g],
                32,
            ]
            padded_shapes[f"indices{g}"] = [self.max_nb_spikes]
            # Waveform padding must be 0.0 to match parse_serialized_sequence
            # and all masking/validity checks in the model pipeline.
            padding_values[f"group{g}"] = tf.constant(0.0, dtype=tf.float32)
            padding_values[f"indices{g}"] = tf.constant(0, dtype=tf.int32)

        return padded_shapes, padding_values

    def _get_dataset_options(self):
        # We shuffle the datasets and cache it - this way the training samples are randomized for each epoch
        # and each mini-batch contains a representative sample of the training set.
        # nSteps represent the buffer size of the shuffle operation - 10 seconds worth of buffer starting
        # from the 0-timepoint of the dataset.
        # once an element is selected, its space in the buffer is replaced by the next element (right after the 10s window...)
        # At each epoch, the shuffle order is different.
        # smaller buffer for batched data
        # were talking in number of batches here, not time (so it does not make sense to use params.nSteps)
        # prefetch entire batches
        options = tf.data.Options()
        options.experimental_optimization.apply_default_optimizations = True
        options.experimental_optimization.map_and_batch_fusion = True
        options.experimental_optimization.map_parallelization = True
        options.experimental_optimization.parallel_batch = True
        options.experimental_optimization.filter_fusion = True
        options.experimental_optimization.noop_elimination = True
        options.experimental_distribute.auto_shard_policy = (
            tf.data.experimental.AutoShardPolicy.DATA
        )
        # get max num of cpu cores minus 1 for data loading
        options.threading.private_threadpool_size = max(1, os.cpu_count() - 1)
        options.threading.max_intra_op_parallelism = 1
        return options

    def load_parsed_dataset(
        self,
        base_path: str,
        keys: List[str] = ["train", "test"],
        featDesc: Optional[Dict] = None,
        dimOutput: Optional[int] = None,
    ) -> Dict[str, tf.data.Dataset]:
        """
        Load datasets that were previously saved using _save_datasets_to_tfrec.

        Parameters
        ----------
        base_path : str
            Base path for the TFRecord files.
        keys : list of str
            The dataset keys to load (e.g., ['train', 'test']).
        featDesc : dict, optional
            The feature description to use for parsing. If None, uses a default that
            handles variable position dimensions.

        Returns
        -------
        datasets : dict
            Dictionary of loaded tf.data.Dataset objects.
        """
        if dimOutput is not None:
            self.params.dimOutput = dimOutput

        if featDesc is None:
            # Default featDesc that handles variable length pos and groups
            featDesc = {
                "pos_index": tf.io.FixedLenFeature([], tf.int64),
                "pos": tf.io.FixedLenFeature([2], tf.float32),
                "length": tf.io.FixedLenFeature([], tf.int64),
                "groups": tf.io.VarLenFeature(tf.int64),
                "time": tf.io.FixedLenFeature([], tf.float32),
                "time_behavior": tf.io.FixedLenFeature([], tf.float32),
                "indexInDat": tf.io.VarLenFeature(tf.int64),
            }
            for g in range(self.params.nGroups):
                featDesc[f"group{g}"] = tf.io.VarLenFeature(tf.float32)

        datasets = {}
        for key in keys:
            file_path = f"{base_path}_{key}.tfrec"
            if not os.path.exists(file_path):
                print(f"Warning: File {file_path} does not exist. Skipping.")
                continue

            print(f"Loading {key} dataset from {file_path}...")

            raw_dataset = tf.data.TFRecordDataset(file_path)

            def _parse_function(example_proto):
                return tf.io.parse_single_example(example_proto, featDesc)

            dataset = raw_dataset.map(_parse_function, num_parallel_calls=4)

            def map_parse_serialized_sequence(*vals):
                return nnUtils.parse_serialized_sequence(self.params, *vals)

            # Re-apply the parsing logic to get the correct shapes (e.g., reshaping groups)
            dataset = dataset.map(
                map_parse_serialized_sequence,
                num_parallel_calls=4,
            )

            datasets[key] = dataset

        return datasets

    def create_optimized_parse_function(
        self,
        augmentation: bool = False,
        augmentation_config: Optional[NeuralDataAugmentation] = None,
        count_spikes: bool = False,
    ):
        if augmentation and augmentation_config:
            n_groups = self.params.nGroups
            group_keys = [f"group{g}" for g in range(n_groups)]
            indices_keys = [f"indices{g}" for g in range(n_groups)]

            @tf.function
            def optimized_parse_with_augmentation(tensors):
                # 1. Identify Spike Groups
                original_groups = {k: tensors[k] for k in group_keys}

                # 2. Call the Vectorized Augmentation logic
                # This returns a dict where every tensor has a new leading 'augmentation' dimension
                return nnUtils.apply_group_augmentation(
                    tensors,
                    original_groups,
                    self.params,
                    augmentation_config,
                    group_keys,
                    indices_keys,
                    count_spikes,
                )

            return optimized_parse_with_augmentation
        else:
            # If no augmentation, it's just a pass-through because
            # parse_serialized_sequence already ran.
            raise ValueError(
                "Augmentation must be enabled and config provided to create optimized parse function."
            )

    def _save_single_dataset_to_tfrec(self, dataset, output_path):
        """Helper to save a single unbatched, non-repeating dataset to TFRecord"""

        # Serialize function
        def serialize_example(example_dict):
            feature_dict = {}
            for key, value in example_dict.items():
                if isinstance(value, tf.Tensor):
                    value = value.numpy()
                if isinstance(value, np.ndarray):
                    if value.dtype in [np.float32, np.float64]:
                        feature_dict[key] = tf.train.Feature(
                            float_list=tf.train.FloatList(value=value.flatten())
                        )
                    elif value.dtype in [np.int32, np.int64]:
                        feature_dict[key] = tf.train.Feature(
                            int64_list=tf.train.Int64List(value=value.flatten())
                        )
                    else:
                        feature_dict[key] = tf.train.Feature(
                            bytes_list=tf.train.BytesList(value=[value.tobytes()])
                        )
                elif isinstance(value, (int, np.integer)):
                    feature_dict[key] = tf.train.Feature(
                        int64_list=tf.train.Int64List(value=[int(value)])
                    )
                elif isinstance(value, (float, np.floating)):
                    feature_dict[key] = tf.train.Feature(
                        float_list=tf.train.FloatList(value=[float(value)])
                    )
                elif isinstance(value, (str, bytes)):
                    if isinstance(value, str):
                        value = value.encode()
                    feature_dict[key] = tf.train.Feature(
                        bytes_list=tf.train.BytesList(value=[value])
                    )
            example_proto = tf.train.Example(
                features=tf.train.Features(feature=feature_dict)
            )
            return example_proto.SerializeToString()

        if os.path.exists(output_path):
            print(f"File {output_path} already exists. Skipping save.")
            return

        writer = tf.io.TFRecordWriter(output_path)
        try:
            # Iterate safely (handle tuples if present, though unmapped dataset should be dict)
            for batch in tqdm(dataset, desc=f"Writing to TFRecord: {output_path}"):
                if isinstance(batch, tuple):
                    inputs, targets = batch
                    # Merge targets back into inputs if needed
                    # But at this stage 'pos' should be in inputs if not mapped yet.
                    # If mapped, targets usually contains 'pos'.
                    combined = {**inputs, **targets}
                else:
                    combined = batch

                serialized = serialize_example(combined)
                writer.write(serialized)
        finally:
            writer.close()
        print(f"Successfully saved to {output_path}")

    def _save_single_dataset_to_parquet(self, dataset, output_path):
        """Helper to save a single unbatched, non-repeating dataset to Parquet"""
        if os.path.exists(output_path):
            print(f"File {output_path} already exists. Skipping save.")
            return

        df = self.convert_tfrec_to_pandas(
            dataset, desc=f"Converting to Pandas: {output_path}"
        )
        if df.shape[0] > 0:
            df.to_parquet(output_path)
            print(f"Successfully saved to {output_path}")
        else:
            print(f"No data to save for {output_path}")

    def _save_datasets_to_tfrec(self, datasets, base_path):
        """
        Legacy wrapper: Use _save_single_dataset_to_tfrec for individual datasets.
        This function handles iteration over dataset dict for backward compatibility.
        Warning: This may fail if datasets are batched or infinite (train).
        """
        for key, dataset in datasets.items():
            path = f"{base_path}_{key}.tfrec"
            # Skip only truly infinite streams to preserve legacy helper usability.
            card = tf.data.experimental.cardinality(dataset)
            if card == tf.data.experimental.INFINITE_CARDINALITY:
                print(f"Skipping infinite dataset '{key}' in legacy TFRecord save.")
                continue
            LSTMandSpikeNetwork._save_single_dataset_to_tfrec(self, dataset, path)

    def _save_datasets_to_parquet(self, datasets, base_path):
        """Legacy wrapper"""
        for key, dataset in datasets.items():
            path = f"{base_path}_{key}.parquet"
            card = tf.data.experimental.cardinality(dataset)
            if card == tf.data.experimental.INFINITE_CARDINALITY:
                print(f"Skipping infinite dataset '{key}' in legacy Parquet save.")
                continue
            LSTMandSpikeNetwork._save_single_dataset_to_parquet(self, dataset, path)

    def convert_tfrec_to_pandas(
        self, dataset, flatten=True, desc="Converting to Pandas"
    ):
        all_data = []
        for example in tqdm(dataset, desc=desc):
            if isinstance(example, tuple):
                inputs, _ = example
            else:
                inputs = example

            row_data = {}
            for k, v in inputs.items():
                val = v.numpy()
                # Parquet (via Arrow) doesn't like multidimensional arrays in object columns.
                # We flatten arrays with ndim > 1 to ensure compatibility.
                if val.ndim > 1 and flatten:
                    # Store as a flattened 1D array inside the cell
                    row_data[k] = [val.reshape(-1)]
                else:
                    # For 1D or scalars, wrap in list for 1-row DataFrame construction
                    row_data[k] = [val] if val.ndim == 1 else val

            all_data.append(pd.DataFrame(row_data))
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    def decode_predictions(
        self,
        preds: Dict,
        y_true=None,
        fit_temperature: bool = False,
        T_scaling: Optional[float] = None,
        l_function: Optional[Callable] = None,
        **kwargs,
    ) -> Dict:
        """
        Consolidated decoding and post-processing of model predictions.

        Args:
            preds (dict): Dictionary of predictions from model (indexed by target_structure keys).
            y_true (np.ndarray, optional): Concatenated ground truth (matches behavioral data).
            fit_temperature (bool): Whether to fit temperature scaling.
            T_scaling (float, optional): Temperature scaling factor.
            l_function (callable, optional): Linearization function.
            **kwargs: Additional parameters.

        Returns:
            dict: Decoded predictions and metadata.
            OR
            float: If fit_temperature is True, returns the fitted temperature value.
        """
        results = {}
        use_heatmap = getattr(self.params, "GaussianHeatmap", False)

        # 1. Handle main position head if it's a heatmap (CHUNKING FIX)
        if use_heatmap and "pos_2d" in preds:
            raw_logits = preds["pos_2d"]  # Can be HDF5 dataset or numpy array
            total_samples = raw_logits.shape[0]

            if fit_temperature and y_true is not None:
                # Temperature fitting requires everything in memory
                output_logits = np.asarray(raw_logits)
                if len(output_logits.shape) == 2:
                    H, W = self.params.GaussianGridSize
                    output_logits = tf.reshape(output_logits, [-1, H, W])

                start, end = self.target_structure["pos_2d"]["slice"]
                y_pos_2d = y_true[:, start:end]
                val_targets = self.gaussian_heatmap_targets_tf(y_pos_2d)
                T_cal = self.GaussianHeatmap.fit_temperature(
                    output_logits, val_targets, iters=400
                )
                return T_cal

            # Decode in chunks to prevent GPU OOM on massive sleep epochs
            chunk_size = 10000
            xy_list, maxp_list, Hn_list, var_list, logits_list = [], [], [], [], []

            for i in range(0, total_samples, chunk_size):
                chunk = np.asarray(raw_logits[i : i + chunk_size])

                if len(chunk.shape) == 2:
                    H, W = self.params.GaussianGridSize
                    chunk = tf.reshape(chunk, [-1, H, W])

                if T_scaling is not None:
                    chunk = chunk / T_scaling

                # Decode via Mixin
                c_xy, c_maxp, c_Hn, c_var = self.decode_and_uncertainty_tf(chunk)

                xy_list.append(
                    c_xy.numpy() if hasattr(c_xy, "numpy") else np.asarray(c_xy)
                )
                maxp_list.append(
                    c_maxp.numpy() if hasattr(c_maxp, "numpy") else np.asarray(c_maxp)
                )
                Hn_list.append(
                    c_Hn.numpy() if hasattr(c_Hn, "numpy") else np.asarray(c_Hn)
                )
                var_list.append(
                    c_var.numpy() if hasattr(c_var, "numpy") else np.asarray(c_var)
                )
                logits_list.append(
                    chunk.numpy() if hasattr(chunk, "numpy") else np.asarray(chunk)
                )

            # Concatenate chunks safely
            xy_np = np.concatenate(xy_list, axis=0)
            maxp_np = np.concatenate(maxp_list, axis=0)
            Hn_np = np.concatenate(Hn_list, axis=0)
            var_np = np.concatenate(var_list, axis=0)
            logits_np = np.concatenate(logits_list, axis=0)

            # NEW: Split Multi-Token Sequences into center pred
            if len(xy_np.shape) == 3:  # (Batch, K, 2)
                K = xy_np.shape[1]
                center = K // 2
                H, W = self.params.GaussianGridSize

                results.update(
                    {
                        "pos_2d": xy_np[:, center, :],  # Center prediction
                        "pos_2d_k": xy_np,  # Full K sequence
                        "maxp": maxp_np[:, center],  # Center max probability
                        "maxp_k": maxp_np,
                        "Hn": Hn_np[:, center],  # Center entropy
                        "Hn_k": Hn_np,
                        "var_total": var_np[:, center],  # Center variance
                        "var_total_k": var_np,
                        "logits_hw": np.reshape(logits_np[:, center, :], (-1, H, W)),
                        "logits_hw_k": logits_np,
                        "T_scaling": T_scaling,
                    }
                )
            else:
                results.update(
                    {
                        "pos_2d": xy_np,
                        "logits_hw": logits_np,
                        "var_total": var_np,
                        "Hn": Hn_np,
                        "maxp": maxp_np,
                        "T_scaling": T_scaling,
                    }
                )

        # 2. Reconstruct featurePred by looping through target_structure
        reconstructed_parts = []
        for name, spec in self.target_structure.items():
            if "latent" in name:
                continue

            if name == "pos_2d" and use_heatmap:
                reconstructed_parts.append(results["pos_2d"])
            elif name in preds:
                pred_val = (
                    preds[name].numpy()
                    if hasattr(preds[name], "numpy")
                    else preds[name]
                )
                if (
                    "classification" in name.lower()
                    or "int" in name.lower()
                    or name.lower() == "direction"
                ):
                    pred_val = np.round(pred_val).astype(int)
                reconstructed_parts.append(pred_val)

        if reconstructed_parts:
            results["featurePred"] = np.concatenate(reconstructed_parts, axis=-1)

        # 3. Handle latent explicitly
        if "latent_contrastive" in preds:
            latent_pred = (
                preds["latent_contrastive"].numpy()
                if hasattr(preds["latent_contrastive"], "numpy")
                else preds["latent_contrastive"]
            )
            if self.learnable_contrastive_temperature and latent_pred.shape[-1] > 1:
                results["latent_temperature"] = latent_pred[:, -1:]
                latent_pred = latent_pred[:, :-1]
            results["latent_contrastive"] = latent_pred

        if "latent_output_pooled" in preds:
            latent_output = (
                preds["latent_output_pooled"].numpy()
                if hasattr(preds["latent_output_pooled"], "numpy")
                else preds["latent_output_pooled"]
            )
            results["latent_output_pooled"] = latent_output

        # 4. Linear projections / ID score
        if (
            l_function
            and results.get("featurePred") is not None
            and "lin" not in self.target.lower()
        ):
            projPredPos, linearPred = l_function(results["featurePred"][:, :2])
            results["projPred"] = projPredPos
            results["linearPred"] = linearPred
            if y_true is not None:
                projTruePos, linearTrue = l_function(y_true[:, :2])
                results["projTruePos"] = projTruePos
                results["linearTrue"] = linearTrue
        elif "lin" in self.target.lower() and reconstructed_parts:
            results["projPred"] = None
            results["linearPred"] = results["featurePred"][:, 0]
            if y_true is not None:
                results["projTruePos"] = None
                results["linearTrue"] = y_true[:, 0]

        return results

    def test(self, behaviorData, **kwargs):
        """
        Test the model on a given behaviorData in a single pass.

        Args
        ----------
        behaviorData : dict
            Dictionary containing the behavioral data, including 'Times', 'Speed', and 'Positions'.
        l_function : callable, optional
            Function to apply to the predicted and true positions, by default None.
        windowSizeMS : int, optional
            Size of the window in milliseconds, by default 36.
        useSpeedFilter : bool, optional
            Whether to use the speed filter, by default False.
        useTrain : bool, optional
            Whether to use the training epochs, by default False.
        useTest : bool, optional
            Whether to use the testing epochs, by default True.
        onTheFlyCorrection : bool, optional
            Whether to apply on-the-fly correction to the positions, by default False.
        isPredLoss : bool, optional
            Whether to use the prediction loss model, by default False.
        speedValue : float, optional
            Custom speed value to filter the data, by default None.
        phase : str, optional
            Phase of the experiment (e.g., 'train', 'test'), by default None.
        template : str, optional
            Template for the data, by default None.

        """
        # Unpack kwargs
        l_function = kwargs.get("l_function", [])
        windowSizeMS = kwargs.pop("windowSizeMS", 36)
        useSpeedFilter = kwargs.get("useSpeedFilter", False)
        useTrain = kwargs.get("useTrain", False)
        useTest = kwargs.get("useTest", True)
        onTheFlyCorrection = kwargs.get("onTheFlyCorrection", False)
        isPredLoss = kwargs.get("isPredLoss", False)
        speedValue = kwargs.get("speedValue", None)
        phase = kwargs.get("phase", None)
        template = kwargs.get("template", None)
        fit_temperature = kwargs.get("fit_temperature", False)
        T_scaling = kwargs.get("T_scaling", None)
        strideFactor = kwargs.get("strideFactor", 1)
        extract_spikes_counts = kwargs.get("extract_spikes_counts", False)
        shuffle = kwargs.pop("shuffle", False)
        batch_size = kwargs.pop("batch_size", 32)

        # Enforce single window size for testing
        if isinstance(windowSizeMS, list):
            if len(windowSizeMS) > 1:
                raise ValueError(
                    f"Interleaved datasets are not supported for testing. "
                    f"Pass a single window size instead of {windowSizeMS}."
                )
            winMS = int(windowSizeMS[0])
        elif isinstance(windowSizeMS, (int, np.integer)):
            winMS = int(windowSizeMS)
        else:
            raise ValueError(
                f"windowSizeMS must be an int or 1-element list, got {type(windowSizeMS)}"
            )

        os.makedirs(os.path.join(self.folderResult, str(winMS)), exist_ok=True)

        # Load weights
        if len(behaviorData["Times"].get("lossPredSetEpochs", [])) > 0 and isPredLoss:
            self.model.load_weights(
                os.path.join(self.folderModels, str(winMS), "savedModels", "predLoss")
            )
            print("Loading the weights of the predLoss trained network")
        else:
            loaded = self.try_load_model(
                winMS=winMS,
                model_path=os.path.join(
                    self.folderModels, str(winMS), "savedModels", "full_cp.weights.h5"
                ),
                isPredLoss=False,
            )
            if not loaded:
                print("Loading from savedModels failed, trying full checkpoint...")
                self.model.load_weights(
                    os.path.join(self.folderModels, str(winMS), "full", "cp.weights.h5")
                )

        # Speed & epoch masks
        if speedValue is None:
            speedMask = behaviorData["Times"]["speedFilter"]
        else:
            speedMask = speedValue > behaviorData["Speed"]

        if speedMask.shape[0] != behaviorData["Times"]["speedFilter"].shape[0]:
            warnings.warn("The speed mask must be the same length as the speed filter")

        epochMask = get_epochs_mask(
            behaviorData=behaviorData, useTrain=useTrain, useTest=useTest
        )
        totMask = (speedMask * epochMask) if useSpeedFilter else epochMask

        if speedMask.shape[0] != totMask.shape[0]:
            from importData import rawdata_parser

            rawdata_parser.speed_filter(
                self.projectPath.folder, phase=phase, template=template, overWrite=True
            )
            raise ValueError(
                "Speed mask length mismatch. Re-generated speed filter; relaunch test()."
            )

        # Load single-window dataset
        filename = (
            f"dataset_stride{winMS}_factor{strideFactor}.tfrec"
            if strideFactor > 1
            else f"dataset_stride{winMS}.tfrec"
        )
        datasets, counts = self._dataset_loading_pipeline(
            filename,
            winMS,
            behaviorData,
            totMask,
            inference_mode=True,
            onTheFlyCorrection=onTheFlyCorrection,
            shuffle=shuffle,
            speedMask=speedMask,
            batch_size=batch_size,
            **kwargs,
        )

        if kwargs.get("return_datasets", False):
            return datasets, counts

        dataset = datasets["test"]

        save_parsed_tfrec = kwargs.get("save_parsed_tfrec", None)
        if save_parsed_tfrec is not None:
            assert not useSpeedFilter, (
                "Cannot use speed filter when saving parsed TFRecord"
            )
            pos_index = np.arange(len(behaviorData["Positions"]))
            final_speedMask = np.column_stack([pos_index, speedMask]).astype(np.float32)
            np.save(f"{save_parsed_tfrec}_speedMask_{phase}.npy", final_speedMask)
            return

        # ---------------------------------------------------------------------
        # 1. OOM-SAFE SINGLE-PASS INFERENCE + METADATA EXTRACTION
        # ---------------------------------------------------------------------
        import gc

        print(
            f"Inferring & extracting metadata for {phase} dataset (OOM-safe single pass)..."
        )

        # Only retain model outputs needed for decoding (drop massive spike_reconstruction / latents)
        keep_heavy_outputs = kwargs.get("keep_heavy_outputs", False)
        ignored_prefixes = ("spike_recon", "latent_")
        active_output_names = [
            name
            for name in self.model.output_names
            if keep_heavy_outputs or not name.startswith(ignored_prefixes)
        ]

        @tf.function(reduce_retracing=True)
        def _infer_step(batch_inputs):
            raw_out = self.model(batch_inputs, training=False)
            if isinstance(raw_out, dict):
                return {
                    k: tf.cast(raw_out[k], tf.float32)
                    for k in active_output_names
                    if k in raw_out
                }
            # Fallback if model returns a list/tuple aligned with self.model.output_names
            out_map = dict(zip(self.model.output_names, raw_out))
            return {
                k: tf.cast(out_map[k], tf.float32)
                for k in active_output_names
                if k in out_map
            }

        max_idx = max(
            spec["slice"][1]
            for name, spec in self.target_structure.items()
            if name != "latent_contrastive"
        )

        # Pre-allocate arrays if total sample count is known (avoids 2x memory spike on concatenate)
        total_expected = None
        if isinstance(counts, dict) and counts.get("test") is not None:
            total_expected = int(counts["test"])

        preds_buffers = {}
        full_feature_true = (
            np.empty((total_expected, max_idx), dtype=np.float32)
            if total_expected is not None
            else None
        )
        full_times = (
            np.empty(total_expected, dtype=np.float64)
            if total_expected is not None
            else None
        )
        full_times_behavior = (
            np.empty(total_expected, dtype=np.float64)
            if total_expected is not None
            else None
        )
        full_pos_index = (
            np.empty(total_expected, dtype=np.int64)
            if total_expected is not None
            else None
        )
        full_speed_filter = None
        full_index_in_dat = None
        dict_spike_counts = {
            f"group{g}_spikes_count": [] for g in range(self.params.nGroups)
        }

        # Fallback lists if total_expected is unknown or exceeds pre-allocated size
        fallback_mode = total_expected is None
        preds_dict_lists = {key: [] for key in active_output_names}
        list_pos, list_times, list_times_behavior = [], [], []
        list_pos_index, list_speed_filter, list_index_in_dat = [], [], []

        cursor = 0
        for inputs, targets in tqdm(dataset, desc="Predicting + Metadata"):
            batch_preds = _infer_step(inputs)

            # Ground truth reconstruction
            b_size = int(next(iter(targets.values())).shape[0])
            batch_y_true = np.zeros((b_size, max_idx), dtype=np.float32)
            for name, spec in self.target_structure.items():
                if name == "latent_contrastive" or name not in targets:
                    continue
                start, end = spec["slice"]
                val = targets[name].numpy()
                if val.ndim == 3:  # Multi-token (Batch, K, Dim) -> center token
                    val = val[:, val.shape[1] // 2, :]
                batch_y_true[:, start:end] = val

            t_np = inputs["time"].numpy().reshape(-1)
            tb_np = inputs["time_behavior"].numpy().reshape(-1)
            pi_np = inputs["pos_index"].numpy().reshape(-1)
            sf_np = (
                inputs["speedFilter"].numpy().reshape(-1)
                if "speedFilter" in inputs
                else None
            )
            idx_dat_np = (
                inputs["indexInDat"].numpy()
                if (extract_spikes_counts and "indexInDat" in inputs)
                else None
            )

            # Switch to fallback if dataset yields more samples than `counts["test"]`
            if not fallback_mode and (cursor + b_size > total_expected):
                fallback_mode = True
                for k, buf in preds_buffers.items():
                    preds_dict_lists[k] = [buf[:cursor]]
                list_pos = [full_feature_true[:cursor]]
                list_times = [full_times[:cursor]]
                list_times_behavior = [full_times_behavior[:cursor]]
                list_pos_index = [full_pos_index[:cursor]]
                if full_speed_filter is not None:
                    list_speed_filter = [full_speed_filter[:cursor]]
                if full_index_in_dat is not None:
                    list_index_in_dat = [full_index_in_dat[:cursor]]
                preds_buffers.clear()
                full_feature_true = full_times = full_times_behavior = (
                    full_pos_index
                ) = None
                full_speed_filter = full_index_in_dat = None

            if not fallback_mode:
                end_cursor = cursor + b_size
                for key in active_output_names:
                    arr = batch_preds[key].numpy()
                    if key not in preds_buffers:
                        preds_buffers[key] = np.empty(
                            (total_expected, *arr.shape[1:]), dtype=arr.dtype
                        )
                    preds_buffers[key][cursor:end_cursor] = arr

                full_feature_true[cursor:end_cursor] = batch_y_true
                full_times[cursor:end_cursor] = t_np
                full_times_behavior[cursor:end_cursor] = tb_np
                full_pos_index[cursor:end_cursor] = pi_np

                if sf_np is not None:
                    if full_speed_filter is None:
                        full_speed_filter = np.empty(total_expected, dtype=sf_np.dtype)
                    full_speed_filter[cursor:end_cursor] = sf_np

                if idx_dat_np is not None:
                    if full_index_in_dat is None:
                        full_index_in_dat = np.empty(
                            (total_expected, *idx_dat_np.shape[1:]),
                            dtype=idx_dat_np.dtype,
                        )
                    full_index_in_dat[cursor:end_cursor] = idx_dat_np

                cursor = end_cursor
            else:
                for key in active_output_names:
                    preds_dict_lists[key].append(batch_preds[key].numpy())
                list_pos.append(batch_y_true)
                list_times.append(t_np)
                list_times_behavior.append(tb_np)
                list_pos_index.append(pi_np)
                if sf_np is not None:
                    list_speed_filter.append(sf_np)
                if idx_dat_np is not None:
                    list_index_in_dat.append(idx_dat_np)

            if extract_spikes_counts:
                for g in range(self.params.nGroups):
                    key = f"group{g}_spikes_count"
                    if key in inputs:
                        dict_spike_counts[key].append(inputs[key].numpy())

        # Finalize arrays (slice pre-allocated buffers to exact `cursor` count)
        if not fallback_mode:
            preds_dict = {k: buf[:cursor] for k, buf in preds_buffers.items()}
            full_feature_true = full_feature_true[:cursor]
            full_times = full_times[:cursor]
            full_times_behavior = full_times_behavior[:cursor]
            full_pos_index = full_pos_index[:cursor]
            if full_speed_filter is not None:
                windowmaskSpeed = full_speed_filter[:cursor]
            elif speedMask is not None:
                windowmaskSpeed = speedMask[full_pos_index]
            else:
                windowmaskSpeed = np.ones_like(full_pos_index, dtype=bool)
            if full_index_in_dat is not None:
                list_index_in_dat = [full_index_in_dat[:cursor]]
        else:
            preds_dict = {
                k: np.concatenate(v, axis=0) for k, v in preds_dict_lists.items() if v
            }
            full_feature_true = np.concatenate(list_pos, axis=0)
            full_times = np.concatenate(list_times, axis=0).flatten()
            full_times_behavior = np.concatenate(list_times_behavior, axis=0).flatten()
            full_pos_index = np.concatenate(list_pos_index, axis=0).flatten()
            if len(list_speed_filter) > 0:
                windowmaskSpeed = np.concatenate(list_speed_filter, axis=0).flatten()
            elif speedMask is not None:
                windowmaskSpeed = speedMask[full_pos_index]
            else:
                windowmaskSpeed = np.ones_like(full_pos_index, dtype=bool)
            preds_dict_lists.clear()
            list_pos.clear()
            list_times.clear()
            list_times_behavior.clear()
            list_pos_index.clear()
            list_speed_filter.clear()

        gc.collect()

        decoded_results = self.decode_predictions(
            preds=preds_dict,
            y_true=full_feature_true,
            fit_temperature=fit_temperature,
            T_scaling=T_scaling,
            l_function=l_function,
        )

        if fit_temperature:
            return decoded_results

        featureTrue = np.reshape(
            full_feature_true, [decoded_results["featurePred"].shape[0], -1]
        )

        testOutput = {
            "featureTrue": featureTrue,
            "times": full_times,
            "times_behavior": full_times_behavior,
            "posLoss": None,
            "posIndex": full_pos_index,
            "speedMask": windowmaskSpeed,
        }
        for name, spec in decoded_results.items():
            testOutput[name] = spec

        # ---------------------------------------------------------------------
        # 3. OPTIONAL CSV, METRICS & SAVE
        # ---------------------------------------------------------------------
        if extract_spikes_counts:
            csv_path = os.path.join(
                self.folderResult, str(winMS), f"spikes_count_{phase}.csv"
            )
            if not os.path.exists(csv_path) and not useSpeedFilter:
                data_dict = {
                    "posIndex": full_pos_index,
                    "indexInDat": [
                        row.tolist() for batch in list_index_in_dat for row in batch
                    ],
                }
                for g in range(self.params.nGroups):
                    key = f"group{g}_spikes_count"
                    if len(dict_spike_counts[key]) > 0:
                        data_dict[key] = np.concatenate(
                            dict_spike_counts[key], axis=0
                        ).astype(int)
                pd.DataFrame(data_dict).to_csv(csv_path, index=False)

        self._compute_metrics_and_plots(
            featurePred=decoded_results["featurePred"],
            featureTrue=featureTrue,
            phase=phase,
            windowSizeMS=winMS,
            testOutput=testOutput,
            sleep=False,
        )
        self.saveResults(testOutput, folderName=winMS, phase=phase)
        return testOutput

    def _extract_metadata_from_dataset(
        self,
        dataset,
        speedMask: Optional[np.ndarray] = None,
        extract_spikes_counts: bool = False,
    ):
        print("Extracting metadata...")
        list_pos = []
        list_times = []
        list_times_behavior = []
        list_pos_index = []
        list_groups = []
        list_speed_filter = []
        list_index_in_dat = []

        dict_spike_counts = {
            f"group{g}_spikes_count": [] for g in range(self.params.nGroups)
        }

        for inputs, targets in tqdm(dataset, desc="Gathering metadata"):
            # Reconstruct full Y ground truth from individual target heads
            max_idx = 0
            for name, spec in self.target_structure.items():
                if name == "latent_contrastive":
                    continue  # Skip latent for ground truth reconstruction
                max_idx = max(max_idx, spec["slice"][1])

            batch_size = next(iter(targets.values())).shape[0]
            batch_y_true = np.zeros((batch_size, max_idx), dtype=np.float32)

            for name, spec in self.target_structure.items():
                if name == "latent_contrastive":
                    continue  # Skip latent for ground truth reconstruction
                if name in targets:
                    start, end = spec["slice"]
                    val = targets[name].numpy()

                    # INFO: If multi-token (Batch, K, Dim), take center pred
                    if len(val.shape) == 3:
                        K = val.shape[1]
                        val = val[:, K // 2, :]  # Center token

                    batch_y_true[:, start:end] = val

            list_pos.append(batch_y_true)
            list_times.append(inputs["time"].numpy())
            list_times_behavior.append(inputs["time_behavior"].numpy())
            list_pos_index.append(inputs["pos_index"].numpy())
            list_index_in_dat.append(inputs["indexInDat"].numpy())
            list_groups.append(inputs["groups"].numpy())

            if "speedFilter" in inputs:
                list_speed_filter.append(inputs["speedFilter"].numpy())

            if extract_spikes_counts:
                for g in range(self.params.nGroups):
                    key = f"group{g}_spikes_count"
                    if key in inputs:
                        dict_spike_counts[key].append(inputs[key].numpy())

        print("Concatenating results...")
        # full_pred_features and full_pos_loss are already arrays/None from predict

        full_feature_true = np.concatenate(list_pos, axis=0)
        full_times = np.concatenate(list_times, axis=0).flatten()
        full_times_behavior = np.concatenate(list_times_behavior, axis=0).flatten()
        full_pos_index = np.concatenate(list_pos_index, axis=0).flatten()

        if len(list_speed_filter) > 0:
            windowmaskSpeed = np.concatenate(list_speed_filter, axis=0).flatten()
        elif speedMask is not None:
            print("Looking up speed mask from original array...")
            windowmaskSpeed = speedMask[full_pos_index]
        else:
            print("No speed mask provided or found in dataset. Defaulting to all True.")
            windowmaskSpeed = np.ones_like(full_pos_index, dtype=bool)

        return (
            full_feature_true,
            full_times,
            full_times_behavior,
            full_pos_index,
            windowmaskSpeed,
            dict_spike_counts,
            list_index_in_dat,
        )

    def _compute_metrics_and_plots(
        self, featurePred, featureTrue, phase, windowSizeMS, testOutput, sleep=False
    ):
        """Helper to compute additional metrics and generate visualizations"""
        print(f"Calculating additional metrics for {phase}...")
        target = str(self.params.target).lower()

        metrics = {}
        # 2D Position Metrics
        if "pos" in target:
            # MSE on 2D positions
            dist_sq = np.nansum((featurePred[:, :2] - featureTrue[:, :2]) ** 2, axis=1)
            metrics["mse_2d"] = np.nanmean(dist_sq)
            metrics["rmse_2d"] = np.sqrt(metrics["mse_2d"])
            metrics["max_error"] = np.nanmax(np.sqrt(dist_sq))
            testOutput["residuals"] = featurePred - featureTrue

        # Classification Metrics
        if "classification" in target or "int" in target:
            metrics["accuracy"] = np.nanmean(featurePred == featureTrue)

        # Polar/Direction Metrics
        if "direction" in target or "head" in target:
            # Assume angles are in radians if single column, or unit vectors if 2 columns
            if featurePred.shape[1] == 1:
                # Circular MAE
                diff = (featurePred - featureTrue + np.pi) % (2 * np.pi) - np.pi
                metrics["circular_mae"] = np.nanmean(np.abs(diff))
                metrics["bias"] = np.nanmean(diff)
            elif featurePred.shape[1] == 2:
                # Dot product for unit vectors
                cos_sim = np.nansum(featurePred * featureTrue, axis=1) / (
                    np.linalg.norm(featurePred, axis=1)
                    * np.linalg.norm(featureTrue, axis=1)
                    + 1e-8
                )
                metrics["angular_error"] = np.nanmean(
                    np.arccos(np.clip(cos_sim, -1, 1))
                )

        testOutput["metrics"] = metrics
        print(f"Metrics: {metrics}")

        # VISUALIZATIONS
        if "pos" in target and featurePred.shape[1] >= 2:
            print("Generating quiver plot...")
            plt.figure(figsize=(10, 10))
            # Sample for clarity if too many points
            n = len(featurePred)
            step = max(1, n // 500)
            p_true = featureTrue[::step, :2]
            res = (featurePred - featureTrue)[::step, :2]
            plt.quiver(
                p_true[:, 0],
                p_true[:, 1],
                res[:, 0],
                res[:, 1],
                scale_units="xy",
                angles="xy",
                scale=1,
                alpha=0.6,
                color="red",
            )
            plt.title(f"Position Residuals - {phase} ({windowSizeMS}ms)")
            plt.xlabel("X")
            plt.ylabel("Y")

            # Save plot path
            if sleep:
                plot_folder = os.path.join(
                    self.folderResultSleep, str(windowSizeMS), phase
                )
            else:
                plot_folder = os.path.join(self.folderResult, str(windowSizeMS))

            os.makedirs(plot_folder, exist_ok=True)
            plot_path = os.path.join(plot_folder, f"quiver_residuals_{phase}.png")
            plt.savefig(plot_path)
            plt.close()
            testOutput["quiver_plot_path"] = plot_path

    def testSleep(self, behaviorData, **kwargs):
        """
        Test the network on sleep epochs.

        parameters:
        ______________________________________________________
        behaviorData : dict
            dictionary containing the behavioral data. In particular, it needs to contain the following keys:
            - Times : dict with sleepNames and sleepEpochs keys
        l_function : Callable, optional
        windowSizeMS : int, the size of the window used to decode the sleep epochs.
        windowSizeDecoder : int, the size of the window used to train the network. If None, it will be set to windowSizeMS.
        isPredLoss : bool
        """
        import gc

        l_function = kwargs.get("l_function", [])
        windowSizeDecoder = kwargs.get("windowSizeDecoder", None)
        windowSizeMS = kwargs.pop("windowSizeMS", 36)
        isPredLoss = kwargs.get("isPredLoss", False)
        strideFactor = kwargs.get("strideFactor", 1)
        T_scaling = kwargs.get("T_scaling", None)
        extract_spikes_counts = kwargs.get("extract_spikes_counts", False)
        keep_heavy_outputs = kwargs.get("keep_heavy_outputs", False)
        decode_chunk_size = int(kwargs.get("decode_chunk_size", 50000))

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

        out_base_dir = os.path.join(self.folderResultSleep, folderName)
        os.makedirs(out_base_dir, exist_ok=True)

        assert isinstance(strideFactor, int), "Stride factor must be an integer"
        windowStride, strideFactor = get_stride_from_args(windowSizeMS, strideFactor)
        # Load weights once
        if len(behaviorData["Times"].get("lossPredSetEpochs", [])) > 0 and isPredLoss:
            self.model.load_weights(
                os.path.join(
                    self.folderModels, str(windowSizeDecoder), "savedModels", "predLoss"
                ),
            )
            print("Loading the weights of the predLoss trained network")
        else:
            loaded = self.try_load_model(
                winMS=int(windowSizeDecoder),
                model_path=os.path.join(
                    self.folderModels,
                    str(windowSizeDecoder),
                    "savedModels",
                    "full_cp.weights.h5",
                ),
                isPredLoss=False,
            )
            if not loaded:
                print("loading from savedModels failed, trying full checkpoint ")
                self.model.load_weights(
                    os.path.join(
                        self.folderModels,
                        str(windowSizeDecoder),
                        "full",
                        "cp.weights.h5",
                    ),
                )
                print(
                    f"Loading the weights of the trained network from full checkpoint with {windowSizeDecoder=}"
                )

        # Filter outputs to avoid OOM from (N, 320, 192) spike_reconstruction
        ignored_prefixes = ("spike_recon",)
        active_output_names = [
            name
            for name in self.model.output_names
            if keep_heavy_outputs or not name.startswith(ignored_prefixes)
        ]

        @tf.function(reduce_retracing=True)
        def _infer_sleep_step(batch_inputs):
            raw_out = self.model(batch_inputs, training=False)
            if isinstance(raw_out, dict):
                return {
                    k: tf.cast(raw_out[k], tf.float32)
                    for k in active_output_names
                    if k in raw_out
                }
            out_map = dict(zip(self.model.output_names, raw_out))
            return {
                k: tf.cast(out_map[k], tf.float32)
                for k in active_output_names
                if k in out_map
            }

        print("decoding sleep epochs (OOM-safe single-pass mode)")
        predictions = {}

        for idsleep, sleepName in enumerate(behaviorData["Times"]["sleepNames"]):
            timeSleepStart = behaviorData["Times"]["sleepEpochs"][2 * idsleep][0]
            timeSleepStop = behaviorData["Times"]["sleepEpochs"][2 * idsleep + 1][0]

            if strideFactor > 1:
                sleepFilename = f"datasetSleep_stride{str(windowSizeMS)}_factor{str(strideFactor)}.tfrec"
            else:
                sleepFilename = f"datasetSleep_stride{str(windowSizeMS)}.tfrec"

            print(
                f"Decoding sleep epoch: {sleepName} ({(timeSleepStop - timeSleepStart) / 3600:.2f} h) "
                f"from {timeSleepStart} to {timeSleepStop} | {sleepFilename}."
            )

            totMask = get_epochs_mask(
                behaviorData=behaviorData,
                sleepEpochs=[[timeSleepStart, timeSleepStop]],
            )

            if isinstance(windowSizeMS, int) or len(windowSizeMS) == 1:
                ws_scalar = (
                    windowSizeMS[0] if isinstance(windowSizeMS, list) else windowSizeMS
                )
                datasets, counts = self._dataset_loading_pipeline(
                    sleepFilename,
                    ws_scalar,
                    behaviorData,
                    totMask,
                    inference_mode=True,
                    onTheFlyCorrection=False,
                    shuffle=False,
                    is_sleep=True,
                    timeSleepStart=timeSleepStart,
                    timeSleepStop=timeSleepStop,
                    **kwargs,
                )
            elif isinstance(windowSizeMS, list):
                sub_datasets_test = []
                sub_counts = []
                for ws in windowSizeMS:
                    tmp_stride_factor = strideFactor
                    w_stride = round(ws / 1000 / tmp_stride_factor, 4)
                    if w_stride < 0.036 and ws / 1000 == 0.036:
                        tmp_stride_factor = 1
                    sub_fname = (
                        f"datasetSleep_stride{str(ws)}_factor{str(tmp_stride_factor)}.tfrec"
                        if tmp_stride_factor > 1
                        else f"datasetSleep_stride{str(ws)}.tfrec"
                    )
                    ds, c_sub = self._dataset_loading_pipeline(
                        sub_fname,
                        ws,
                        behaviorData,
                        totMask,
                        inference_mode=True,
                        onTheFlyCorrection=False,
                        shuffle=False,
                        is_sleep=True,
                        timeSleepStart=timeSleepStart,
                        timeSleepStop=timeSleepStop,
                        is_interleaving_subdataset=True,
                        **kwargs,
                    )
                    if "test" in ds:
                        sub_datasets_test.append(ds["test"])
                    sub_counts.append(c_sub)

                batch_size = kwargs.get("batch_size", self.params.batch_size)
                interleaved_ds_test = (
                    tf.data.Dataset.sample_from_datasets(
                        sub_datasets_test,
                        weights=None,
                        stop_on_empty_dataset=True,
                        seed=42,
                    )
                    .batch(batch_size, drop_remainder=True)
                    .prefetch(4)
                )
                datasets = {"test": interleaved_ds_test}
                counts = sub_counts[windowSizeMS.index(max(windowSizeMS))]
            else:
                raise ValueError(
                    f"windowSizeMS must be int or list of ints, got {type(windowSizeMS)}"
                )

            if kwargs.get("return_datasets", False):
                return datasets, counts

            dataset = datasets["test"]
            temp_h5_path = os.path.join(out_base_dir, f"temp_{sleepName}.h5")
            staging_path = temp_h5_path + ".tmp"
            if os.path.exists(staging_path):
                os.remove(staging_path)

            # -----------------------------------------------------------------
            # 1. SINGLE-PASS INFERENCE + METADATA STREAMED TO DISK (HDF5)
            # -----------------------------------------------------------------
            total_samples = 0
            with h5py.File(staging_path, "w") as h5f:
                for x_inputs, _ in tqdm(dataset, desc=f"Inferring {sleepName}"):
                    batch_preds = _infer_sleep_step(x_inputs)
                    b_len = int(x_inputs["time"].shape[0])

                    meta_items = {
                        "_meta_times": x_inputs["time"]
                        .numpy()
                        .reshape(b_len)
                        .astype(np.float64),
                        "_meta_posIndex": x_inputs["pos_index"]
                        .numpy()
                        .reshape(b_len)
                        .astype(np.int32),
                    }
                    if extract_spikes_counts and "indexInDat" in x_inputs:
                        meta_items["_meta_indexInDat"] = (
                            x_inputs["indexInDat"].numpy().astype(np.int32)
                        )

                    for key in active_output_names:
                        arr = batch_preds[key].numpy()
                        # Keep spatial logits in float32 for accurate softmax; downcast latents to float16
                        if arr.dtype == np.float32 and key.startswith("latent_"):
                            arr = arr.astype(np.float16)
                        meta_items[key] = arr

                    for ds_name, arr in meta_items.items():
                        if ds_name not in h5f:
                            h5f.create_dataset(
                                ds_name,
                                data=arr,
                                maxshape=(None, *arr.shape[1:]),
                                chunks=(min(max(b_len, 256), 4096), *arr.shape[1:]),
                            )
                        else:
                            dset = h5f[ds_name]
                            cur = dset.shape[0]
                            dset.resize(cur + arr.shape[0], axis=0)
                            dset[cur:] = arr

                    total_samples += b_len

            os.replace(staging_path, temp_h5_path)

            # -----------------------------------------------------------------
            # 2. CHUNKED DECODING FROM HDF5 (BOUNDED RAM)
            # -----------------------------------------------------------------
            if total_samples == 0:
                print(
                    f"Warning: 0 windows found for sleep epoch {sleepName}. Skipping."
                )
                if os.path.exists(temp_h5_path):
                    os.remove(temp_h5_path)
                continue

            decoded_chunks = {}
            with h5py.File(temp_h5_path, "r") as h5f:
                full_times = h5f["_meta_times"][:]
                full_pos_index = h5f["_meta_posIndex"][:]
                full_index_in_dat = (
                    h5f["_meta_indexInDat"][:]
                    if "_meta_indexInDat" in h5f
                    else np.empty((0,), dtype=np.int32)
                )

                pred_keys = [k for k in active_output_names if k in h5f]
                for c_start in range(0, total_samples, decode_chunk_size):
                    c_end = min(c_start + decode_chunk_size, total_samples)
                    chunk_preds = {k: h5f[k][c_start:c_end] for k in pred_keys}
                    chunk_decoded = self.decode_predictions(
                        preds=chunk_preds,
                        T_scaling=T_scaling,
                        l_function=l_function,
                    )
                    for k_dec, v_dec in chunk_decoded.items():
                        if (
                            isinstance(v_dec, np.ndarray)
                            and v_dec.ndim >= 1
                            and v_dec.shape[0] == (c_end - c_start)
                        ):
                            decoded_chunks.setdefault(k_dec, []).append(v_dec)
                        elif k_dec not in decoded_chunks:
                            decoded_chunks[k_dec] = v_dec

            decoded_results = {
                k: (np.concatenate(v, axis=0) if isinstance(v, list) else v)
                for k, v in decoded_chunks.items()
            }
            decoded_chunks.clear()

            sleep_res = {
                "times": full_times,
                "posIndex": full_pos_index,
                "indexInDat": full_index_in_dat,
            }
            for name, spec in decoded_results.items():
                if name not in sleep_res:
                    sleep_res[name] = spec

            for k in [
                "projPred",
                "projTruePos",
                "linearPred",
                "linearTrue",
                "logits_hw",
                "var_total",
                "Hn",
                "maxp",
                "T_scaling",
            ]:
                if k in decoded_results:
                    sleep_res[k] = decoded_results[k]

            print(f"Saving results for sleep epoch: {sleepName}")
            self.saveResults(
                sleep_res,
                folderName=folderName,
                sleep=True,
                sleepName=sleepName,
                phase="",
            )

            # Retain lightweight summary in return dict; free large arrays immediately
            predictions[sleepName] = {
                "times": sleep_res["times"],
                "posIndex": sleep_res["posIndex"],
                "featurePred": sleep_res.get("featurePred"),
                "Hn": sleep_res.get("Hn"),
                "maxp": sleep_res.get("maxp"),
            }
            del (
                sleep_res,
                decoded_results,
                full_times,
                full_pos_index,
                full_index_in_dat,
            )
            if os.path.exists(temp_h5_path):
                os.remove(temp_h5_path)
            gc.collect()

        return predictions

    def get_theweights(self, behaviorData, windowSizeMS, isPredLoss=0):
        print("Loading the weights of the trained network")
        if len(behaviorData["Times"].get("lossPredSetEpochs", [])) > 0 and isPredLoss:
            self.model.load_weights(
                os.path.join(
                    self.folderModels, str(windowSizeMS), "predLoss" + "/cp.ckpt"
                )
            )
        else:
            self.model.load_weights(
                os.path.join(self.folderModels, str(windowSizeMS), "full" + "/cp.ckpt")
            )
        wdata = []
        for layer in self.model.layers:
            if hasattr(layer, "get_weights"):
                wdata.extend(layer.get_weights())
        # reshaped_w = [tf.reshape(w,(2,3,1,8)) if w.shape == (2,3,8,16) else w for w in wdata]
        # return reshaped_w
        return wdata

    def _apply_oversampling_resampling(self, dataset, windowSizeMS, shuffle=True):
        """
        Apply oversampling resampling to the training dataset to balance the samples
        and promote uniform distribution on the maze space.

        This method:
        1. Computes repeat factors for underrepresented spatial bins
        2. Attaches repetition counts to examples for adaptive augmentation
        3. Returns metadata to enable per-example augmentation in the pipeline

        Args:
            dataset : tf.data.Dataset
                The training dataset to be resampled.
            windowSizeMS : int
                The window size in milliseconds.
            shuffle : bool, optional
                Whether to shuffle the dataset after resampling, by default True.

        Returns:
            tf.data.Dataset
                The resampled training dataset with attached rep_factor metadata.
            counts
                np.ndarray
                The counts of samples in each bin before resampling.
            expected_counts_after
                np.ndarray
                The expected counts of samples in each bin after resampling.
        """
        print("Using vectorized oversampling resampling on the training set")

        if not hasattr(self, "GaussianHeatmap") or self.GaussianHeatmap is None:
            raise ValueError(
                "GaussianHeatmap is not initialized. Please ensure it is properly set up before calling oversampling."
            )

        GRID_H, GRID_W = (
            self.GaussianHeatmap.GRID_H,
            self.GaussianHeatmap.GRID_W,
        )
        stride = int(getattr(self.params, "oversampling_stride", 5))
        self.coarse_H = int(np.ceil(GRID_H / stride))
        self.coarse_W = int(np.ceil(GRID_W / stride))
        forbid_fine = self.GaussianHeatmap.forbid_mask_tf.numpy()
        FORBID_coarse = np.zeros((self.coarse_H, self.coarse_W), dtype=bool)

        for y in range(self.coarse_H):
            for x in range(self.coarse_W):
                block = forbid_fine[
                    y * stride : (y + 1) * stride, x * stride : (x + 1) * stride
                ]
                if block.size > 0 and np.all(block > 0):
                    FORBID_coarse[y, x] = True

        forbid_coarse_tf = tf.constant(FORBID_coarse, dtype=tf.bool)
        coarse_H, coarse_W = self.coarse_H, self.coarse_W
        target_percentile = float(
            getattr(self.params, "oversampling_target_percentile", 95.0)
        )
        if target_percentile <= 1:
            warnings.warn(
                f"Target percentile {target_percentile} is <= 1. Assuming it is a fraction and converting to percentage."
            )
            target_percentile *= 100.0

        max_repeat = int(getattr(self.params, "oversampling_max_repeat", 4))
        stats_path = os.path.join(
            self.folderResult, str(windowSizeMS), "oversampling_stats.pkl"
        )

        if not os.path.exists(stats_path):
            os.makedirs(os.path.dirname(stats_path), exist_ok=True)
            dataset_positions = []
            for ex in dataset:
                pos = ex["pos"].numpy()
                if pos.shape[0] >= 2 and np.all(np.isfinite(pos[:2])):
                    dataset_positions.append(pos[:2])

            if len(dataset_positions) == 0:
                print(
                    "No valid positions found for oversampling. Returning original dataset."
                )
                return dataset, np.array([]), np.array([])

            positions = np.asarray(dataset_positions, dtype=np.float32)
            x_c_np = (positions[:, 0] * coarse_W).astype(np.int32).clip(0, coarse_W - 1)
            y_c_np = (positions[:, 1] * coarse_H).astype(np.int32).clip(0, coarse_H - 1)
            coarse_bins = y_c_np * coarse_W + x_c_np

            counts = np.bincount(coarse_bins, minlength=coarse_H * coarse_W).astype(
                np.float32
            )
            counts[FORBID_coarse.flatten()] = 0
            allowed_bins = counts > 0

            target_count = np.percentile(counts[allowed_bins], target_percentile)
            rep_factors = np.ones_like(counts, dtype=np.int64)
            rep_factors[allowed_bins] = np.ceil(
                target_count / np.maximum(counts[allowed_bins], 1.0)
            ).astype(np.int64)
            rep_factors = np.clip(rep_factors, 1, max_repeat)

            drop_forbidden = bool(
                getattr(self.params, "oversampling_drop_forbidden", False)
            )

            with open(stats_path, "wb") as f:
                pickle.dump(
                    {
                        "counts": counts,
                        "rep_factors": rep_factors,
                        "drop_forbidden": drop_forbidden,
                    },
                    f,
                )
        else:
            print("Loading oversampling stats from disk...")
            with open(stats_path, "rb") as f:
                stats = pickle.load(f)
                counts = stats["counts"]
                rep_factors = stats["rep_factors"]
                drop_forbidden = stats["drop_forbidden"]
                allowed_bins = counts > 0

        rep_factors_tf = tf.constant(rep_factors, dtype=tf.int32)
        dataset_before_oversampling = dataset

        # --- OPTIMIZED BATCHED VECTORIZED OVERSAMPLING ---
        @tf.function
        def batched_map_bin_class(pos_batch):
            x = tf.cast(
                tf.clip_by_value(pos_batch[:, 0] * coarse_W, 0, coarse_W - 1), tf.int32
            )
            y = tf.cast(
                tf.clip_by_value(pos_batch[:, 1] * coarse_H, 0, coarse_H - 1), tf.int32
            )
            forbidden_here = tf.gather_nd(forbid_coarse_tf, tf.stack([y, x], axis=-1))
            return tf.where(forbidden_here, -1, y * coarse_W + x)

        @tf.function
        def batched_repeat(batch_dict):
            idx = batched_map_bin_class(batch_dict["pos"])

            # Prevent tf.gather from crashing on -1 by clipping to 0
            safe_idx = tf.maximum(idx, 0)

            # Lookup repeat factors safely
            num_repeats = tf.where(
                idx >= 0,
                tf.gather(rep_factors_tf, safe_idx),
                tf.constant(0 if drop_forbidden else 1, dtype=tf.int32),
            )

            # 1. Native C++ tensor repetition
            repeated_batch = {
                k: tf.repeat(v, num_repeats, axis=0) for k, v in batch_dict.items()
            }

            # 2. Build metadata masks natively
            max_rep = tf.reduce_max(num_repeats)
            is_valid = tf.sequence_mask(num_repeats, maxlen=max_rep)
            is_copy = tf.logical_and(is_valid, tf.range(max_rep) > 0)

            flat_valid = tf.reshape(is_valid, [-1])
            flat_is_copy = tf.reshape(is_copy, [-1])

            repeated_batch["__oversampled_copy"] = tf.boolean_mask(
                flat_is_copy, flat_valid
            )
            repeated_batch["__rep_factor"] = tf.repeat(num_repeats, num_repeats, axis=0)

            return repeated_batch

        # Batch, repeat entirely in C++, then unbatch
        dataset = dataset.batch(512)
        dataset = dataset.map(batched_repeat, num_parallel_calls=4)
        dataset = dataset.unbatch()

        dataset_after_oversampling = dataset

        if shuffle:
            dataset = dataset.shuffle(buffer_size=100000, seed=42)

        expected_counts_after = counts.copy()
        expected_counts_after[allowed_bins] = (
            counts[allowed_bins] * rep_factors[allowed_bins]
        )

        cv_before = counts[allowed_bins].std() / max(counts[allowed_bins].mean(), 1e-8)
        cv_after = expected_counts_after[allowed_bins].std() / max(
            expected_counts_after[allowed_bins].mean(), 1e-8
        )
        print(
            f"Oversampling coarse bins: stride={stride}, allowed={allowed_bins.sum()}, "
            f"target_pct={target_percentile:.1f}, max_repeat={max_repeat}, "
            f"CV before={cv_before:.4f}, CV expected after={cv_after:.4f}"
        )

        from neuroencoders.importData.gui_elements import OversamplingVisualizer

        if not os.path.exists(
            os.path.join(
                self.folderResult, str(windowSizeMS), "oversampling_effect.png"
            )
        ):
            dataset_before_viz = dataset_before_oversampling.shuffle(
                2000, reshuffle_each_iteration=True
            )
            dataset_after_viz = dataset_after_oversampling.shuffle(
                2000, reshuffle_each_iteration=True
            )
            l_func = (
                self.Linearizer.pykeops_linearization
                if getattr(self, "Linearizer", None) is not None
                and getattr(self.Linearizer, "pykeops_linearization", None) is not None
                else None
            )
            visualizer = OversamplingVisualizer(self.GaussianHeatmap, l_function=l_func)
            visualizer.visualize_oversampling_effect(
                dataset_before_viz,
                dataset_after_viz,
                stride=stride,
                max_samples=300000,
                path=os.path.join(
                    self.folderResult, str(windowSizeMS), "oversampling_effect.png"
                ),
            )

        return dataset, counts, expected_counts_after

    def get_artificial_spikes(
        self,
        behaviorData: dict,
        windowSizeMS: int = 36,
        useSpeedFilter: bool = False,
        useTrain: bool = False,
        useTest: bool = True,
        isPredLoss: bool = False,
        strideFactor: int = 1,
        phase: str = "test",
        extract_waveforms: bool = False,
        save: bool = True,
        pad_shanks: bool = False,
        groups_list=None,
        file_path=None,
        **kwargs,
    ):
        """
        Extract CNN-level embeddings for every spike from the inference dataset,
        using the backend-safe SpikeEncoder tracer framework for Keras 3.

        Returns:
            dict with:
                cnn_features  : (N, feature_dim)
                group_ids     : (N,)
                posIndex      : (N,)
                indexInDat    : (N,)
        """
        if groups_list is None:
            groups_list = [g for g in range(self.params.nGroups)]
        if not isinstance(groups_list, list):
            groups_list = [groups_list]

        len(groups_list)

        print("Loading trained weights...")
        if len(behaviorData["Times"].get("lossPredSetEpochs", [])) > 0 and isPredLoss:
            self.model.load_weights(
                os.path.join(
                    self.folderModels, str(windowSizeMS), "savedModels", "predLoss"
                ),
            )
        else:
            try:
                self.model = tf.keras.models.load_model(
                    os.path.join(
                        self.folderModels,
                        str(windowSizeMS),
                        "savedModels",
                        "full_model.keras",
                    ),
                )
            except (FileNotFoundError, ValueError):
                print("fallback loading full/cp.ckpt weights...")
                try:
                    self.model.load_weights(
                        os.path.join(
                            self.folderModels, str(windowSizeMS), "full", "cp.ckpt"
                        ),
                        skip_mismatch=True,
                    )
                except (FileNotFoundError, ValueError):
                    self.model.load_weights(
                        os.path.join(
                            self.folderModels,
                            str(windowSizeMS),
                            "full",
                            "cp.weights.h5",
                        ),
                        skip_mismatch=True,
                    )

        # --- Build the same total mask used in test() ---
        epochMask = get_epochs_mask(
            behaviorData=behaviorData, useTrain=useTrain, useTest=useTest
        )

        if useSpeedFilter:
            speedMask = behaviorData["Times"]["speedFilter"]
        else:
            speedMask = np.ones_like(epochMask, dtype=bool)

        totMask = speedMask * epochMask

        # --- Load dataset using SAME pipeline as test() ---
        filename = (
            f"dataset_stride{windowSizeMS}_factor{strideFactor}.tfrec"
            if strideFactor > 1
            else f"dataset_stride{windowSizeMS}.tfrec"
        )

        datasets, _ = self._dataset_loading_pipeline(
            filename,
            windowSizeMS,
            behaviorData,
            totMask,
            inference_mode=True,
            extract_spikes_counts=False,
            shuffle=False,
            phase=phase,
        )
        dataset = datasets["test"]

        from keras import ops as kops

        sequence_processor = None
        for layer in self.model.layers:
            if (
                "spike_sequence_processor" in layer.name
                or "SpikeSequenceProcessor" in type(layer).__name__
            ):
                sequence_processor = layer
                break
        if sequence_processor is None:
            raise ValueError(
                "Could not locate SpikeSequenceProcessor layer inside the active model graph."
            )

        spike_encoder = sequence_processor.spike_encoder
        waveform_inputs = self.model.inputs[: self.params.nGroups]

        # Build symbolic mask tracing using backend-agnostic ops
        all_group_masks = []
        for g in range(self.params.nGroups):
            group_data = waveform_inputs[g]
            not_zero = kops.not_equal(group_data, 0.0)
            g_mask = kops.any(not_zero, axis=[-1, -2])
            all_group_masks.append(g_mask)

        # Route symbolics directly to output channels
        group_latents_raw = spike_encoder(
            waveform_inputs, mask=all_group_masks, training=False
        )
        multi_model = tf.keras.Model(
            inputs=self.model.inputs,
            outputs=group_latents_raw,
            name="inference_extractor",
        )

        @tf.function
        def forward(batch, model):
            return model(batch, training=False)

        print("Extracting submodel spike latents cleanly across functional channels...")

        all_features = []
        all_group_ids = []
        all_posIndex = []
        all_indexInDat = []
        all_inds = []
        max_nChan = max(self.params.nChannelsPerGroup[g] for g in groups_list)

        if extract_waveforms:
            all_waveforms = []  # GLOBAL list matching all_features
            zero_pad_waveform = {
                g: np.zeros((self.params.nChannelsPerGroup[g], 32)) for g in groups_list
            }
            global_pad = np.zeros((max_nChan, 32))
        else:
            all_waveforms = None

        for batch_inputs, _ in dataset:
            # fetch posIndex and indexInDat for this batch
            batch_posIndex = batch_inputs["pos_index"].numpy()  # size (batch_size,)
            batch_indexInDat = batch_inputs[
                "indexInDat"
            ].numpy()  # size (max_n_spikes,)

            # Executed batch pass outputs list: [ (Batch, MaxSpikesPerGroup, nFeatures) x n_groups ]
            batch_outputs = forward(batch_inputs, multi_model)

            for g in groups_list:
                # 1. Grab output tensor for group g and convert to NumPy array
                group_tensor = batch_outputs[g]
                if hasattr(group_tensor, "numpy"):
                    group_tensor = group_tensor.numpy()

                # 2. !!! RE-SHAPE TO MATCH ORIGINAL PIPELINE !!!
                # Flatten the Batch and MaxSpikes dimensions down into a single 2D continuous array:
                # (Batch * MaxSpikes, nFeatures)
                raw_features = group_tensor.reshape(-1, group_tensor.shape[-1])

                # 3. Resume original reordering code exactly as written
                zero_pad = np.zeros_like(raw_features[0:1, :])  # shape (1, dim)
                raw_features = np.concatenate(
                    [zero_pad, raw_features], 0
                )  # add 0-vector

                # Indices mapping to original spike order
                inds = batch_inputs[f"indices{g}"].numpy()  # shape (N,)

                # reorder to match spike stream
                ordered_feats = np.take(raw_features, inds, axis=0)

                if pad_shanks:
                    n_chan_g = ordered_feats.shape[1]
                    if n_chan_g < max_nChan:
                        pad_shape = (
                            ordered_feats.shape[0],
                            max_nChan - n_chan_g,
                        ) + ordered_feats.shape[2:]
                        pad = np.zeros(pad_shape)
                        ordered_feats = np.concatenate([ordered_feats, pad], axis=1)

                if extract_waveforms:
                    wf_batch = batch_inputs[
                        f"group{g}"
                    ].numpy()  # (Batch, MaxSpikesPerGroup, nChan_g, 32)
                    n_chan_g = wf_batch.shape[
                        2
                    ]  # Shape layout changed to index 2 due to 4D representation

                    # Flatten 4D batch inputs into standard continuous sequence row segments: (Batch * MaxSpikes, Channels, Time)
                    wf_batch_flat = wf_batch.reshape(-1, n_chan_g, 32)

                    # pad index 0 (like feature zero_pad)
                    wf_padded = np.concatenate(
                        [zero_pad_waveform[g][None, :, :], wf_batch_flat], axis=0
                    )

                    # reorder exactly like features
                    wf_ordered = np.take(wf_padded, inds, axis=0)

                    # pad to max channels with zeros
                    if n_chan_g < max_nChan:
                        pad = global_pad[
                            n_chan_g:max_nChan, :
                        ]  # (max_nChan - n_chan_g, 32)
                        pad_expanded = np.broadcast_to(
                            pad[None, :, :], (wf_ordered.shape[0], pad.shape[0], 32)
                        )
                        wf_ordered = np.concatenate([wf_ordered, pad_expanded], axis=1)

                    all_waveforms.append(wf_ordered)

                all_features.append(ordered_feats)
                all_group_ids.append(np.full(ordered_feats.shape[0], g))
                all_posIndex.append(batch_posIndex)
                all_indexInDat.append(batch_indexInDat)
                all_inds.append(inds)

        # --- Concatenate all groups ---
        cnn_features = np.concatenate(all_features, axis=0)
        group_ids = np.concatenate(all_group_ids, axis=0)
        posIndex = np.concatenate(all_posIndex, axis=0)
        indexInDat = np.concatenate(all_indexInDat, axis=0)
        inds = np.concatenate(all_inds, axis=0)
        if extract_waveforms:
            all_waveforms = np.concatenate(all_waveforms, axis=0)

        result = {
            "cnn_features": cnn_features,
            "group_ids": group_ids,
            "posIndex": posIndex,
            "indexInDat": indexInDat,
            "indices": inds,
        }

        # optional save
        if save:
            out_file = (
                os.path.join(
                    self.folderResult, str(windowSizeMS), "artificial_spikes.pkl"
                )
                if file_path is None
                else file_path
            )
            print(f"Saving artificial spikes to {out_file}...")
            import dill as pickle

            with open(out_file, "wb") as f:
                pickle.dump(result, f)

            if extract_waveforms:
                out_file = os.path.join(
                    self.folderResult,
                    str(windowSizeMS),
                    "artificial_waveforms.pkl",
                )
                print(f"Saving artificial spikes waveforms to {out_file}...")
                with open(out_file, "wb") as f:
                    pickle.dump(all_waveforms, f)

        return result, all_waveforms

    def get_artificial_spikes_old(
        self,
        behaviorData: dict,
        windowSizeMS: int = 36,
        useSpeedFilter: bool = False,
        useTrain: bool = False,
        useTest: bool = True,
        isPredLoss: bool = False,
        strideFactor: int = 1,
        phase: str = "test",
        extract_waveforms: bool = False,
        layer_name="outputCNN",
        save: bool = True,
        pad_shanks: bool = False,
        groups_list=None,
        file_path=None,
    ):
        """
        Extract CNN-level embeddings for every spike from the inference dataset,
        using the SAME preprocessing pipeline as `test()`.

        Returns:
            dict with:
                cnn_features  : (N, feature_dim)
                group_ids     : (N,)
                posIndex      : (N,)
                indexInDat    : (N,)
        """
        if groups_list is None:
            groups_list = [g for g in range(self.params.nGroups)]
        if not isinstance(groups_list, list):
            groups_list = [groups_list]

        nGroups = len(groups_list)

        if isinstance(layer_name, str):
            layer_name = [f"{layer_name}{g}" for g in groups_list]

        print("Loading trained weights...")
        if len(behaviorData["Times"].get("lossPredSetEpochs", [])) > 0 and isPredLoss:
            self.model.load_weights(
                os.path.join(
                    self.folderModels, str(windowSizeMS), "savedModels", "predLoss"
                ),
            )
        else:
            try:
                self.model = tf.keras.models.load_model(
                    os.path.join(
                        self.folderModels,
                        str(windowSizeMS),
                        "savedModels",
                        "full_model.keras",
                    ),
                )
            except FileNotFoundError:
                print("fallback loading full/cp.ckpt")
                try:
                    self.model.load_weights(
                        os.path.join(
                            self.folderModels, str(windowSizeMS), "full", "cp.ckpt"
                        ),
                        skip_mismatch=True,
                    )
                except (FileNotFoundError, ValueError):
                    self.model.load_weights(
                        os.path.join(
                            self.folderModels,
                            str(windowSizeMS),
                            "full",
                            "cp.weights.h5",
                        ),
                        skip_mismatch=True,
                    )

        # --- Build the same total mask used in test() ---
        epochMask = get_epochs_mask(
            behaviorData=behaviorData, useTrain=useTrain, useTest=useTest
        )

        if useSpeedFilter:
            speedMask = behaviorData["Times"]["speedFilter"]
        else:
            speedMask = np.ones_like(epochMask, dtype=bool)

        totMask = speedMask * epochMask

        # --- Load dataset using SAME pipeline as test() ---
        filename = (
            f"dataset_stride{windowSizeMS}_factor{strideFactor}.tfrec"
            if strideFactor > 1
            else f"dataset_stride{windowSizeMS}.tfrec"
        )

        datasets, _ = self._dataset_loading_pipeline(
            filename,
            windowSizeMS,
            behaviorData,
            totMask,
            inference_mode=True,
            extract_spikes_counts=False,
            shuffle=False,
            phase=phase,
        )
        dataset = datasets["test"]

        # Build multi-output model once
        layers = [self.model.get_layer(name=l_name).output for l_name in layer_name]

        multi_model = tf.keras.Model(inputs=self.model.input, outputs=layers)

        @tf.function
        def forward(batch, model):
            return model(batch, training=False)

        print(
            f"Extracting CNN embeddings for spikes (output of layers {layer_name[0]}) for {nGroups} groups..."
        )

        all_features = []
        all_group_ids = []
        all_posIndex = []
        all_indexInDat = []
        all_inds = []
        max_nChan = max(self.params.nChannelsPerGroup[g] for g in groups_list)

        if extract_waveforms:
            all_waveforms = []  # GLOBAL list matching all_features
            zero_pad_waveform = {
                g: np.zeros((self.params.nChannelsPerGroup[g], 32)) for g in groups_list
            }
            global_pad = np.zeros((max_nChan, 32))
        else:
            all_waveforms = None

        for batch_inputs, _ in dataset:
            # fetch posIndex and indexInDat for this batch
            batch_posIndex = batch_inputs["pos_index"].numpy()  # size (batch_size,)
            batch_indexInDat = batch_inputs[
                "indexInDat"
            ].numpy()  # size (max_n_spikes,)
            batch_outputs = forward(
                batch_inputs, multi_model
            )  # shape (nGroups, n_spikes_g, dim)

            for g in groups_list:
                # Get raw CNN output for this group
                raw_features = (
                    batch_outputs[g] if nGroups > 1 else batch_outputs
                )  # shape (n_spikes_g, dim)
                zero_pad = np.zeros_like(raw_features[0:1, :])  # shape (1, dim)
                raw_features = np.concatenate(
                    [zero_pad, raw_features], 0
                )  # add 0-vector

                # Indices mapping to original spike order
                inds = batch_inputs[f"indices{g}"].numpy()  # shape (N,)

                # reorder to match spike stream
                ordered_feats = np.take(raw_features, inds, axis=0)

                if pad_shanks:
                    n_chan_g = ordered_feats.shape[1]
                    if n_chan_g < max_nChan:
                        # pad to max channels with zeros
                        # the spike dimension (0) is left untouched, as well as all the next dims (2+)
                        # we need to compute dynamically as ordered_feats.shape is layer dependant
                        pad_shape = (
                            ordered_feats.shape[0],
                            max_nChan - n_chan_g,
                        ) + ordered_feats.shape[2:]
                        pad = np.zeros(pad_shape)
                        ordered_feats = np.concatenate([ordered_feats, pad], axis=1)

                if extract_waveforms:
                    wf_batch = batch_inputs[
                        f"group{g}"
                    ].numpy()  # (n_spikes_g, nChan_g, 32)
                    n_chan_g = wf_batch.shape[1]

                    # pad index 0 (like feature zero_pad)
                    wf_padded = np.concatenate(
                        [zero_pad_waveform[g][None, :, :], wf_batch], axis=0
                    )

                    # reorder exactly like features
                    wf_ordered = np.take(wf_padded, inds, axis=0)

                    # pad to max channels with zeros
                    if n_chan_g < max_nChan:
                        pad = global_pad[
                            n_chan_g:max_nChan, :
                        ]  # (max_nChan - n_chan_g, 32)
                        pad_expanded = np.broadcast_to(
                            pad[None, :, :], (wf_ordered.shape[0], pad.shape[0], 32)
                        )
                        wf_ordered = np.concatenate([wf_ordered, pad_expanded], axis=1)

                    # append to global list (not per-group)
                    all_waveforms.append(wf_ordered)

                all_features.append(ordered_feats)
                all_group_ids.append(np.full(ordered_feats.shape[0], g))
                all_posIndex.append(batch_posIndex)
                all_indexInDat.append(batch_indexInDat)
                all_inds.append(inds)

        # --- Concatenate all groups ---
        cnn_features = np.concatenate(all_features, axis=0)
        group_ids = np.concatenate(all_group_ids, axis=0)
        posIndex = np.concatenate(all_posIndex, axis=0)
        indexInDat = np.concatenate(all_indexInDat, axis=0)
        inds = np.concatenate(all_inds, axis=0)
        if extract_waveforms:
            all_waveforms = np.concatenate(all_waveforms, axis=0)

        result = {
            "cnn_features": cnn_features,
            "group_ids": group_ids,
            "posIndex": posIndex,
            "indexInDat": indexInDat,
            "indices": inds,
        }

        # optional save
        if save:
            out_file = (
                os.path.join(
                    self.folderResult, str(windowSizeMS), "artificial_spikes.pkl"
                )
                if file_path is None
                else file_path
            )
            print(f"Saving artificial spikes to {out_file}...")
            import dill as pickle

            with open(out_file, "wb") as f:
                pickle.dump(result, f)

            if extract_waveforms:
                out_file = os.path.join(
                    self.folderResult,
                    str(windowSizeMS),
                    "artificial_waveforms.pkl",
                )
                print(f"Saving artificial spikes waveforms to {out_file}...")
                with open(
                    out_file,
                    "wb",
                ) as f:
                    pickle.dump(all_waveforms, f)

        return result, all_waveforms

    ########### END OF FULL NETWORK CLASS #####################

    ########### START OF HELPING LSTMandSpikeNetwork FUNCTIONS#####################
    class LRScheduler:
        def __init__(self, lrs, total_epochs=30, warmup_epochs=6, min_lr=1e-6):
            """
            Args:
                lrs: list of learning rates (lrs[0] is used as initial base LR)
                total_epochs: total number of training epochs
                warmup_epochs: number of epochs for linear warmup
                min_lr: minimum learning rate at the end of training
            """
            self.lrs = lrs
            self.initial_lr = lrs[0]
            self.total_epochs = total_epochs
            self.warmup_epochs = warmup_epochs
            self.min_lr = min_lr

        def schedule_fixed(self, epoch, lr):
            if len(self.lrs) == 1:
                return self.lrs[0]
            elif len(self.lrs) == 2:
                return self.lrs[0] if epoch < 10 else self.lrs[1]
            elif len(self.lrs) == 3:
                if epoch < 10:
                    return self.lrs[0]
                elif epoch < 50:
                    return self.lrs[1]
                else:
                    return self.lrs[2]
            else:
                return lr

        def schedule_decay(self, epoch, lr):
            if epoch < 10:
                return lr
            else:
                new_lr = lr * np.exp(-0.01)
                print(f"Epoch {epoch}: learning rate is {new_lr}")
                return float(new_lr)

        def schedule_cosine_warmup(self, epoch, lr):
            """
            Linear warmup followed by Cosine Decay.
            """
            # 1. Linear Warmup
            if epoch < self.warmup_epochs:
                # Linearly increase from approx 0 to initial_lr
                alpha = (epoch + 1) / self.warmup_epochs
                new_lr = self.initial_lr * alpha

            # 2. Cosine Decay
            else:
                # Progress from 0.0 to 1.0 during the decay phase
                decay_steps = self.total_epochs - self.warmup_epochs
                current_step = min(epoch - self.warmup_epochs, decay_steps)

                # Cosine function varies from 1 to -1, mapped to 1 to 0
                cosine_decay = 0.5 * (1 + np.cos(np.pi * current_step / decay_steps))

                # Scale between initial_lr and min_lr
                new_lr = (self.initial_lr - self.min_lr) * cosine_decay + self.min_lr

            print(f"Epoch {epoch}: learning rate is {new_lr:.6f}")
            return float(new_lr)

    def fix_linearizer(self, mazePoints, tsProj):
        ## For the linearization we define two fixed inputs:
        self.maze_points = mazePoints
        self.ts_proj = tsProj
        self.mazePoints_tensor = tf.convert_to_tensor(mazePoints[None, :])
        self.tsProjTensor = tf.convert_to_tensor(tsProj[None, :])

    # used in the data pipepline
    def create_indices(self, vals, shuffle=False):
        """
        Create 1-based relative indices for gathering spikes from each group.
        Non-matching spikes and padded slots (group < 0) are assigned 0.

        Args:
            vals (dict): Dictionary containing the input tensor "groups".
            shuffle (bool): Whether to randomly permute valid group assignments
                            across all slots for a null hypothesis/control.
        Returns:
            dict: Updated dictionary with index tensors stored under "indices{n}".
        """
        groups = vals["groups"]

        if shuffle:
            print(
                "Shuffling valid group assignments across spikes for null hypothesis control."
            )
            valid_mask = groups >= 0
            valid_groups = tf.boolean_mask(groups, valid_mask)
            shuffled_groups = tf.random.shuffle(valid_groups)
            positions = tf.where(valid_mask)
            groups = tf.tensor_scatter_nd_update(groups, positions, shuffled_groups)
            vals["groups"] = groups

        for group_id in range(self.params.nGroups):
            is_in_group = tf.equal(groups, group_id)
            # Generate sequential 1-based IDs (1, 2, 3...) for spikes in this group
            relative_indices = tf.cumsum(tf.cast(is_in_group, tf.int32), axis=-1)
            # Zero out positions that do not belong to this group
            vals[f"indices{group_id}"] = tf.where(is_in_group, relative_indices, 0)

        return vals

    # used in the data pipepline some day?
    def create_indices_w_temporal_sequence(self, vals, addLinearizationTensor=False):
        """
        Create indices for gathering spikes from each group, respecting actual temporal structure.

        Args:
            vals (dict): A dictionary containing the input tensors, including "groups", "group{n}",
                         "indexInDat" (actual spike times), and "time_behavior".
            addLinearizationTensor (bool): Whether to add linearization tensors to the output.

        Returns:
            dict: Updated dictionary with:
                - groups: reshaped to temporal bins (with -1 for empty bins)
                - indices{n}: positions to gather spikes from each group
                - temporal_mask{n}: mask indicating valid time bins
                - time_bins: actual time bins for the sequence
        """
        # Extract actual timing information
        spike_times = tf.sparse.to_dense(vals["indexInDat"])  # Actual sample indices
        original_groups = tf.sparse.to_dense(
            vals["groups"], default_value=-1
        )  # -1 for padding

        # Define temporal resolution (bin size in samples or time units)
        temporal_bin_size = self.params.get("temporalBinSize", 1.0)

        # Calculate relative times for ALL spikes across all groups
        min_time = tf.reduce_min(spike_times)
        relative_times = spike_times - min_time
        max_time = tf.reduce_max(relative_times)

        # Determine total number of temporal bins needed
        n_temporal_bins = tf.cast(tf.math.ceil(max_time / temporal_bin_size), tf.int32)
        n_temporal_bins = tf.maximum(n_temporal_bins, 1)  # At least one bin

        # Map each spike to its temporal bin
        temporal_bin_indices = tf.cast(relative_times / temporal_bin_size, tf.int32)
        temporal_bin_indices = tf.minimum(
            temporal_bin_indices, n_temporal_bins - 1
        )  # Clamp to valid range

        # Extract batch information (assuming groups tensor is already batched)
        # If groups is 1D: [total_spikes], we need batch size from elsewhere
        # If groups is 2D: [batch, max_spikes], extract batch dimension
        original_shape = tf.shape(original_groups)
        is_batched = len(original_groups.shape) > 1

        if is_batched:
            batch_size = original_shape[0]
            max_spikes_per_batch = original_shape[1]
            # Flatten for processing
            original_groups_flat = tf.reshape(original_groups, [-1])
            temporal_bin_indices_flat = tf.reshape(temporal_bin_indices, [-1])

            # Create batch indices
            batch_indices = tf.repeat(tf.range(batch_size), max_spikes_per_batch)
        else:
            # Assume batch_size is set in params
            batch_size = self.params.batch_size
            total_spikes = original_shape[0]
            max_spikes_per_batch = total_spikes // batch_size

            original_groups_flat = original_groups
            temporal_bin_indices_flat = temporal_bin_indices
            batch_indices = tf.repeat(tf.range(batch_size), max_spikes_per_batch)

        # Create new groups tensor with temporal structure
        # Shape: [batch_size, n_temporal_bins]
        # Initialize with -1 (padding/no spike)
        new_groups = tf.fill([batch_size, n_temporal_bins], -1)

        # For each spike, place its group ID at the corresponding temporal bin
        valid_spike_mask = tf.not_equal(original_groups_flat, -1)
        valid_indices = tf.where(valid_spike_mask)[:, 0]

        valid_batch_indices = tf.gather(batch_indices, valid_indices)
        valid_temporal_bins = tf.gather(temporal_bin_indices_flat, valid_indices)
        valid_groups = tf.gather(original_groups_flat, valid_indices)

        # Create linear indices for scatter: batch * n_temporal_bins + temporal_bin
        linear_indices = valid_batch_indices * n_temporal_bins + valid_temporal_bins

        # Handle collisions: if multiple spikes map to same temporal bin
        # Strategy 1: Keep first occurrence (using sparse tensor)
        # Strategy 2: Keep last occurrence (using scatter_nd with updates overwriting)
        # Strategy 3: Mark as special "multi-spike" bin (value could be max(nGroups))

        # Using sparse tensor to keep first occurrence (consistent with original behavior)
        groups_sparse = tf.sparse.SparseTensor(
            indices=tf.expand_dims(linear_indices, 1),
            values=valid_groups,
            dense_shape=[batch_size * n_temporal_bins],
        )
        new_groups_flat = tf.sparse.to_dense(groups_sparse, default_value=-1)
        new_groups = tf.reshape(new_groups_flat, [batch_size, n_temporal_bins])

        # Update vals with the temporally-structured groups
        vals.update({"groups": new_groups})

        # Now create indices for each group with the temporal structure
        for group in range(self.params.nGroups):
            # Find positions where this group has spikes in the NEW temporal structure
            group_mask = tf.equal(new_groups, group)
            spikePosition = tf.where(
                group_mask
            )  # [num_group_spikes, 2] where 2 = [batch_idx, temporal_bin]

            # Get the original spike indices for this group
            original_group_mask = tf.equal(original_groups_flat, group)
            original_group_indices = tf.where(original_group_mask)[:, 0]

            # Map temporal positions to original spike indices
            # For each temporal bin with this group's spike, find which original spike it corresponds to
            group_temporal_bins = tf.gather(
                temporal_bin_indices_flat, original_group_indices
            )
            group_batch_indices = tf.gather(batch_indices, original_group_indices)

            rangeIndices = tf.range(tf.shape(vals["group" + str(group)])[0]) + 1

            # Create linear indices for the temporal structure
            # Total size is now batch_size * n_temporal_bins
            (spikePosition[:, 0] * n_temporal_bins + spikePosition[:, 1])

            # Map: for each position in spikePosition, which original spike index to use
            # Build lookup: (batch, temporal_bin) -> original_spike_index
            group_linear_keys = (
                group_batch_indices * n_temporal_bins + group_temporal_bins
            )

            lookup_sparse = tf.sparse.SparseTensor(
                indices=tf.expand_dims(group_linear_keys, 1),
                values=rangeIndices,
                dense_shape=[batch_size * n_temporal_bins],
            )
            lookup_dense = tf.cast(
                tf.sparse.to_dense(lookup_sparse, default_value=0), dtype=tf.int32
            )

            # The indices tensor: for each position in flattened [batch, temporal_bin],
            # which spike index to gather (0 means use zeroForGather)
            vals.update(
                {
                    "indices" + str(group): lookup_dense,
                    "n_temporal_bins": n_temporal_bins,  # Same for all groups
                }
            )

        # Create zero tensor for gathering
        zeroForGather = tf.zeros([1, self.params.nFeatures])

        vals.update(
            {
                "zeroForGather": zeroForGather,
                "spike_times": spike_times,  # Keep original times for reference
                "temporal_bin_size": temporal_bin_size,
                "n_temporal_bins": n_temporal_bins,
            }
        )

        if addLinearizationTensor:
            vals.update(
                {"mazePoints": self.mazePoints_tensor, "tsProj": self.tsProjTensor}
            )

        return vals

    def losses_fig(self, trainLosses, folderModels, fullModel=True, valLosses=[]):
        if fullModel:
            # Save the data
            df = pd.DataFrame(trainLosses)
            df.to_csv(os.path.join(folderModels, "full", "fullModelLosses.csv"))
            # Plot the figure'
            fig, ax = plt.subplots()
            ax.plot(trainLosses[:, 0], label="train losses")
            ax.set_title("position loss")
            if list(valLosses):
                ax.plot(valLosses[:, 0], label="validation position loss", c="orange")
            # ax[1].plot(trainLosses[:, 1], label="train loss prediction loss")
            # ax[1].set_title("loss predictor loss")
            # ax[1].plot(valLosses[:, 1], label="validation loss prediction loss")
            fig.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(folderModels, "full", "fullModelLosses.png"))
        else:
            # Save the data
            df = pd.DataFrame(trainLosses)
            df.to_csv(os.path.join(folderModels, "predLoss", "predLossModelLosses.csv"))
            # Plot the figure
            fig, ax = plt.subplots()
            ax.plot(trainLosses[:, 0])
            if list(valLosses):
                ax.plot(valLosses)
            fig.tight_layout()
            fig.savefig(
                os.path.join(folderModels, "predLoss", "predLossModelLosses.png")
            )

    def saveResults(
        self,
        test_output,
        folderName=36,
        sleep=False,
        sleepName="Sleep",
        phase=None,
        save_as_pickle=True,  # Kept parameter name for backward compatibility
    ):
        # Manage folders to save
        if sleep:
            folderToSave = os.path.join(
                self.folderResultSleep, str(folderName), sleepName
            )
            if not os.path.isdir(folderToSave):
                os.makedirs(folderToSave)
        else:
            folderToSave = os.path.join(self.folderResult, str(folderName))

        if phase is not None:
            suffix = f"_{phase}" if phase != "" else ""
        else:
            suffix = self.suffix

        # Helper to safely save any array to CSV
        def save_csv(key, data):
            if data is None:
                return

            arr = np.asarray(data)

            if arr.ndim == 0:
                arr = np.atleast_1d(arr)
            elif arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], -1)
            pd.DataFrame(arr).to_csv(os.path.join(folderToSave, f"{key}{suffix}.csv"))

        save_csv("featurePred", test_output["featurePred"])

        # Dynamically save legacy and multi-token keys
        for key in [
            "Hn",
            "maxp",
            "pos_2d_k",
            "maxp_k",
            "Hn_k",
            "var_total_k",
        ]:
            if key in test_output:
                save_csv(key, test_output[key])

        if not sleep:
            save_csv("featureTrue", test_output["featureTrue"])
            if "posLoss" in test_output:
                save_csv("posLoss", test_output["posLoss"])

        save_csv("timeStepsPred", test_output["times"])
        save_csv("posIndex", test_output["posIndex"])

        if "metrics" in test_output:
            import json

            metrics_serializable = {
                k: float(v) if hasattr(v, "__float__") else v
                for k, v in test_output["metrics"].items()
            }
            with open(os.path.join(folderToSave, f"metrics{suffix}.json"), "w") as f:
                json.dump(metrics_serializable, f, indent=4)

        if "residuals" in test_output:
            save_csv("residuals", test_output["residuals"])

        if not sleep and "speedMask" in test_output:
            save_csv("speedMask", test_output["speedMask"])

        for key in [
            "indexInDat",
            "projPredFeature",
            "linearPred",
            "projTrueFeature",
            "linearTrue",
        ]:
            alt_key = key.replace("Feature", "")  # Match the dict key name
            if alt_key in test_output:
                save_csv(key, test_output[alt_key])

        if save_as_pickle:
            filename = os.path.join(folderToSave, f"decoding_results{suffix}.h5")
            compression_filter = hdf5plugin.Zstd(clevel=3)

            with h5py.File(filename, "w") as f:
                for k, v in test_output.items():
                    # Skip empty entries, metrics, and strings
                    if v is None or k == "metrics" or isinstance(v, str):
                        continue

                    # If 'v' is an h5py.Dataset (our disk-backed temp file), copy it in chunks to avoid OOM
                    if isinstance(v, h5py.Dataset):
                        dset = f.create_dataset(
                            k,
                            shape=v.shape,
                            dtype=v.dtype,
                            **compression_filter,
                            chunks=True,
                        )
                        chunk_size = 5000  # Move 5000 frames at a time
                        for i in range(0, v.shape[0], chunk_size):
                            dset[i : i + chunk_size] = v[i : i + chunk_size]
                        continue

                    # Safely extract TF tensors or lists to numpy
                    arr = v.numpy() if hasattr(v, "numpy") else np.asarray(v)

                    # Skip unsupported object dtypes (e.g., ragged lists)
                    if arr.dtype == object:
                        continue

                    # Downcast numeric types to save memory and write bandwidth
                    if arr.dtype == np.float32 and k.lower() not in [
                        "times",
                        "timestepspred",
                    ]:
                        arr = arr.astype(np.float16)
                    elif arr.dtype == np.int64:
                        arr = arr.astype(np.int32)

                    # Scalars (0-D) cannot be chunked or compressed in HDF5
                    if arr.ndim > 0:
                        f.create_dataset(k, data=arr, **compression_filter, chunks=True)
                    else:
                        f.create_dataset(k, data=arr)

    def setup_training_data(self, **kwargs):
        # Unpack kwargs
        behaviorData = kwargs.get("behaviorData", None)

        if behaviorData is None:
            raise ValueError(
                "You must provide behaviorData to setup dynamic dense loss."
            )

        speedMask = behaviorData["Times"]["speedFilter"]
        epochMask = inEpochsMask(
            behaviorData["positionTime"][:, 0], behaviorData["Times"]["trainEpochs"]
        )
        totMask = speedMask * epochMask
        full_training_true_positions = behaviorData["Positions"][totMask, :2]
        self.training_data = full_training_true_positions

    def setup_dynamic_dense_loss(self, **kwargs):
        """
        Call this ONCE before training to fit the DenseWeight model
        """
        from neuroencoders.fullEncoder.nnUtils import DenseLossProcessor

        alpha = kwargs.get("alpha", 1.3)
        verbose = kwargs.get("verbose", False)
        self.dynamicdense_verbose = verbose

        if verbose:
            print("Setting up Dynamic Dense Loss...")

        # Create the processor
        self.dense_loss_processor = DenseLossProcessor(
            maze_points=self.maze_points,
            ts_proj=self.ts_proj,
            alpha=alpha,
            verbose=verbose,
            device=self.deviceName,
        )
        # Fit DenseWeight model on full training dataset
        self.setup_training_data(**kwargs)
        self.dense_loss_processor.fit_dense_weight_model(self.training_data)
        self.training_weights = self.dense_loss_processor.training_weights
        self.linearized_training = self.dense_loss_processor.linearized_training

        # Set up components for your existing code
        self.linearization_layer = self.dense_loss_processor.linearization_layer
        self.weights_layer = self.dense_loss_processor.get_weights_layer()
        import termplotlib as tpl

        # Store the fitted dynamic weights

        self.dw = self.dense_loss_processor.fitted_dw

        if verbose:
            print("✓ Dynamic Dense Loss ready!")
            fig = tpl.figure()
            fig.plot(
                self.linearized_training,
                self.training_weights,
                label="weight of linearized position due to imbalance",
            )
            fig.show()

    # Your existing loss computation (now works with dynamic weights):
    def apply_dynamic_dense_loss(self, temp_pos_loss, true_pos):
        """
        Your existing code - now dynamically computes weights for each batch
        """
        if hasattr(self, "dw") and hasattr(self, "linearization_layer"):
            print("Applying Dynamic Dense Loss reweighting...")

            # Get linearized position for current batch
            _, linearized_pos = self.linearization_layer(true_pos[:, :2])
            if self.dynamicdense_verbose:
                print(f"Loss shape: {temp_pos_loss.shape}")
                print(f"Linearized pos shape: {linearized_pos.shape}")

            # Dynamically compute weights using fitted DenseWeight model
            # This calls the fitted model with current batch samples
            weightings = self.weights_layer(linearized_pos)
            if self.dynamicdense_verbose:
                print(f"Dynamic weights shape: {weightings.shape}")

            # Apply Dense Loss: f_w(α, current_batch) * M(ŷ_i, y_i)
            temp_pos_loss = kops.multiply(temp_pos_loss, weightings[:, tf.newaxis])

            if self.dynamicdense_verbose:
                print("✓ Applied Dynamic Dense Loss reweighting")

        return temp_pos_loss

    def setup_gaussian_heatmap(self, **kwargs):
        # Unpack kwargs
        behaviorData = kwargs.get("behaviorData", None)
        if behaviorData is None:
            raise ValueError(
                "You must provide behaviorData to setup Gaussian Heatmap Layer."
            )
        grid_size = kwargs.get(
            "grid_size", getattr(self.params, "GaussianGridSize", DEFAULT_GRIDSIZE)
        )
        sigma = kwargs.get("sigma", getattr(self.params, "GaussianSigma", 0.08))
        name = kwargs.get("name", "gaussian_heatmap")

        print("Setting up GaussianHeatmapLayer...")
        speedMask = behaviorData["Times"]["speedFilter"]
        epochMask = inEpochsMask(
            behaviorData["positionTime"][:, 0], behaviorData["Times"]["trainEpochs"]
        )
        totMask = speedMask * epochMask
        full_training_true_positions = behaviorData["Positions"][totMask, :2]

        self.gaussian_heatmap_params = {
            "training_positions": full_training_true_positions,
            "grid_size": grid_size,
            "sigma": sigma,
            "device": self.deviceName,
            "maze_params": self.maze_params,
        }
        self.GaussianHeatmap = GaussianHeatmapLayer(
            **self.gaussian_heatmap_params,
            name=name,
            dtype="float32",
        )

    def extract_cnn_model(self):
        """
        Extract CNN feature extractor from the complete model.
        Uses existing CNN layers from the class.

        Returns:
            cnn_model: Model that extracts CNN features and mask from group inputs
        """

        with nnUtils.get_device_context(self.deviceName):
            # This grabs the actual output tensor from the existing model's graph

            # We also need the mask from the processor
            cnn_output_tensor, mask_tensor = self.model.get_layer(
                "spike_sequence_processor"
            ).output[:2]

            # Apply your masking layer to the cnn_output to clean the bias
            cnn_output_tensor._keras_mask = mask_tensor
            clean_cnn_output = MaskingLayer(name="cnn_output_cleaner")(
                cnn_output_tensor
            )

            self.cnn_feature_extractor = tf.keras.Model(
                inputs=self.model.inputs,
                outputs=[clean_cnn_output, mask_tensor],
                name="CNNFeatureExtractor",
            )

        return self.cnn_feature_extractor

    def extract_transformer_only_model(self):
        """
        Extract transformer part using the shared transformer logic.
        Creates new model that takes CNN features as input and returns the transformer output latent representation only.

        Returns:
            transformer_model: Model that processes CNN features through transformer
        """

        with nnUtils.get_device_context(self.deviceName):
            # we assume the input will already be masked and corresponds to allFeatures in the full model

            input_to_posEncoding = tf.keras.layers.Input(
                shape=(self.max_nb_spikes, self.params.sequence_output_dim),
                name="allFeatures",
                dtype="float32",
            )
            mask_input = tf.keras.layers.Input(
                shape=(self.max_nb_spikes,), name="mask_input", dtype="bool"
            )

            policy = tf.keras.mixed_precision.global_policy()
            input_to_posEncoding = kops.cast(
                input_to_posEncoding, dtype=policy.compute_dtype
            )
            mask_input = kops.cast(mask_input, dtype="bool")

            masked_features_layer = MaskingLayer(name="masking_layer_transformer")
            input_to_posEncoding._keras_mask = mask_input
            allFeatures = masked_features_layer(input_to_posEncoding)

            sequence_output = self.transformer_encoder(allFeatures)
            pooled_latent = self.global_pool(sequence_output)

            outputs = {}
            outputs["transformer_output"] = UnMaskingLayer(
                name="transformer_decoder_output", dtype="float32"
            )(pooled_latent)

            self.transformer_only = tf.keras.Model(
                inputs=[input_to_posEncoding, mask_input],
                outputs=outputs,
                name="TransformerModelOnly",
            )

        return self.transformer_only

    def extract_transformer_and_output_model(self):
        """
        Extract transformer part using the shared transformer logic.
        Creates new model that takes CNN features as input and returns both transformer output and final predictions.

        Returns:
            transformer_model: Model that processes CNN features through transformer and outputs predictions
        """

        with nnUtils.get_device_context(self.deviceName):
            # we assume the input will already be masked and corresponds to allFeatures in the full model

            input_to_posEncoding = tf.keras.layers.Input(
                shape=(self.max_nb_spikes, self.params.sequence_output_dim),
                name="allFeatures",
                dtype="float32",
            )
            mask_input = tf.keras.layers.Input(
                shape=(self.max_nb_spikes,), name="mask_input", dtype="bool"
            )

            policy = tf.keras.mixed_precision.global_policy()
            input_to_posEncoding = kops.cast(
                input_to_posEncoding, dtype=policy.compute_dtype
            )
            mask_input = kops.cast(mask_input, dtype="bool")

            masked_features_layer = MaskingLayer(name="masking_layer_transformer")
            input_to_posEncoding._keras_mask = mask_input
            allFeatures = masked_features_layer(input_to_posEncoding)

            sequence_output = self.transformer_encoder(allFeatures)
            pooled_latent = self.global_pool(sequence_output)

            outputs = {}
            for name, head_layer in self.heads.items():
                out = head_layer(pooled_latent)
                if (
                    name == "latent_contrastive"
                    and self.contrastive_temperature_layer is not None
                ):
                    temp = self.contrastive_temperature_layer(out)
                    out = kops.concatenate([out, temp], axis=-1)
                if name == "pos_2d" and "pos" in self.params.target.lower():
                    # Check if heatmap or raw regression
                    if not getattr(self.params, "GaussianHeatmap", False):
                        out = self.ProjectionInMazeLayer(out)

                outputs[name] = UnMaskingLayer(name=name, dtype="float32")(out)

            if "pos_2d" in self.target_structure:
                if self.use_multi_token:
                    # Branch A: Full sequence goes to Multi-Token Head
                    out_heatmap = self.multi_token_head(
                        sequence_output, mask=mask_input
                    )  # multi head can work directly with transformer output
                    outputs["pos_2d"] = UnMaskingLayer(name="pos_2d", dtype="float32")(
                        out_heatmap
                    )
                elif getattr(self.params, "GaussianHeatmap", False):
                    # Branch B: Standard single-step heatmap
                    decoded_x = self.transformer_decoder(
                        pooled_latent
                    )  # moved legacy transformer decoder to here to generate heatmap from pooled latent
                    out_heatmap = self.GaussianHeatmap(decoded_x)
                    outputs["pos_2d"] = UnMaskingLayer(name="pos_2d", dtype="float32")(
                        out_heatmap
                    )

            # for dev only if we want to look at full sequence
            # outputs["latent_output_sequence"] = UnMaskingLayer(
            #     name="latent_output_sequence", dtype="float32"
            # )(sequence_output)

            outputs["latent_output_pooled"] = UnMaskingLayer(
                name="latent_output_pooled", dtype="float32"
            )(pooled_latent)

            tmp_outputs = outputs.copy()

            self.full_transformer = tf.keras.Model(
                inputs=[input_to_posEncoding, mask_input],
                outputs=tmp_outputs,
                name="FullTransformerModel",
            )
            self.full_transformer.compile(
                optimizer=self.optimizer,
                loss=self.loss_dict,
                loss_weights=self.loss_weights,
                metrics=self.metrics_dict,
            )

        return self.full_transformer

    def extract_latent_space_model(self):
        """
        Extract the latent space model that maps CNN features to the transformer output latent space.
        This is useful for analyzing the learned representation or for transfer learning.

        Returns:
            latent_model: Model that maps CNN features to transformer latent space
        """

        with nnUtils.get_device_context(self.deviceName):
            self.latent_space_model = tf.keras.Model(
                inputs=self.inputs,
                outputs=self.tmp_outputs["latent_output_pooled"],
                name="LatentSpaceModel",
            )

        return self.latent_space_model

    def create_separated_models(self):
        """
        Main method to create separated CNN and Transformer models.

        Returns:
            tuple: (cnn_model, transformer_model)
        """

        print("=" * 60)
        print("EXTRACTING CNN MODEL")
        print("=" * 60)
        cnn_model = self.extract_cnn_model()

        print("\n" + "=" * 60)
        print("EXTRACTING TRANSFORMER MODEL")
        print("=" * 60)
        transformer_model = self.extract_transformer_and_output_model()

        print("\n" + "=" * 60)
        print("MODELS CREATED SUCCESSFULLY")
        print("=" * 60)

        return cnn_model, transformer_model

    def fine_tune_transformer(
        self, transformer_model, train_data, val_data, epochs=20, learning_rate=1e-4
    ):
        """
        Fine-tune transformer model with pre-extracted CNN features

        Args:
            transformer_model: Extracted transformer model
            train_data: Training data tuple (inputs, targets)
            val_data: Validation data tuple (inputs, targets)
            epochs: Number of training epochs
            learning_rate: Learning rate for optimization
        """

        print("Fine-tuning Transformer model...")

        # Compile model
        transformer_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=["mse", "mse"],  # For position and loss prediction
            loss_weights=[1.0, 0.1],  # Adjust based on your needs
            metrics=["mae"],
        )

        # Train
        history = transformer_model.fit(
            train_data[0],  # inputs
            train_data[1],  # targets
            validation_data=val_data,
            epochs=epochs,
            verbose=1,
            batch_size=self.params.batch_size,
        )

        return history

    def train_subject_cnn(
        self, cnn_model, train_data, val_data, epochs=10, learning_rate=1e-5
    ):
        """
        Train CNN model for specific subject

        Args:
            cnn_model: Extracted CNN model
            train_data: Training data tuple (inputs, targets)
            val_data: Validation data tuple (inputs, targets)
            epochs: Number of training epochs
            learning_rate: Learning rate for optimization
        """

        print("Training CNN for specific subject...")

        # Compile CNN model
        cnn_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=["mse"] * self.params.nGroups,  # One loss per group
            metrics=["mae"],
        )

        # Train
        history = cnn_model.fit(
            train_data[0],  # inputs
            train_data[1],  # targets
            validation_data=val_data,
            epochs=epochs,
            verbose=1,
            batch_size=self.params.batch_size,
        )

        return history

    def save_separated_models(
        self, cnn_model, transformer_model, base_name="separated"
    ):
        """Save the separated models"""

        cnn_path = f"{base_name}_cnn.h5"
        transformer_path = f"{base_name}_transformer.h5"

        cnn_model.save(cnn_path)
        transformer_model.save(transformer_path)

        print(f"CNN model saved: {cnn_path}")
        print(f"Transformer model saved: {transformer_path}")

        return cnn_path, transformer_path

    def load_separated_models(self, cnn_path, transformer_path):
        """Load separated models"""

        cnn_model = tf.keras.models.load_model(cnn_path)
        transformer_model = tf.keras.models.load_model(transformer_path)

        print(f"CNN model loaded: {cnn_path}")
        print(f"Transformer model loaded: {transformer_path}")

        return cnn_model, transformer_model

    def inference_with_separated_models(
        self,
        cnn_model,
        transformer_model,
        group_data,
        indices_data,
        groups_data,
        pos_data,
    ):
        """
        Perform inference using separated models

        Args:
            cnn_model: CNN feature extractor
            transformer_model: Transformer model
            group_data: List of group input data
            indices_data: List of indices for each group
            groups_data: Groups data
            pos_data: Position data

        Returns:
            predictions: [position_pred, loss_pred]
        """

        # Extract CNN features
        cnn_features = cnn_model.predict(group_data)

        # Combine with other inputs for transformer
        transformer_inputs = (
            list(cnn_features) + list(indices_data) + [groups_data, pos_data]
        )

        # Get final predictions
        predictions = transformer_model.predict(transformer_inputs)
        return predictions

    def try_load_model(
        self,
        winMS: int,
        model_path: Optional[str] = None,
        isPredLoss=False,
        force_weights: bool = False,
    ):
        """
        Try to load a model from the specified path. If the model does not exist, return None.

        Args:
            winMS (int): Window size in milliseconds for the model.
            model_path (str): Path to the model directory.
            isPredLoss (bool): Whether to load the prediction loss model.

        Returns:
            loaded: bool: True if the model was loaded successfully, False otherwise.
        """

        loaded = False
        try:
            try:
                if force_weights:
                    raise ValueError("Force weights is True, skipping full model load.")
                full_model_path = os.path.join(
                    self.folderModels,
                    str(winMS),
                    "savedModels",
                    "full_model.keras",
                )
                self.model = tf.keras.models.load_model(full_model_path)
                print(
                    f"Loaded full keras model for winMS {winMS} from {full_model_path}"
                )
            except Exception as e:
                if model_path is None:
                    model_path = os.path.join(
                        self.folderModels,
                        str(winMS),
                        "savedModels",
                        "full_cp.weights.h5",
                    )

                    warnings.warn(
                        f"Model path should be provided if loading full model fails; will still try with default path: {model_path}"
                    )
                self.model.load_weights(model_path, skip_mismatch=True)
                print(
                    "Could not load the full model in keras format, loaded weights only because:",
                    e,
                )
            loaded = True
        except Exception as e:
            warnings.warn(f"Error loading weights for model at {model_path}: {e}")
        return loaded

    @classmethod
    def clear_session(cls):
        tf.keras.backend.clear_session()


########### END OF HELPING LSTMandSpikeNetwork FUNCTIONS#####################
