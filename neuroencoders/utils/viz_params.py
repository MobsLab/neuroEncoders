#!/usr/bin/env python3

"""
This module defines visualization parameters for plotting functions.
"""

import numpy as np
from cmcrameri import cm as cmc
from matplotlib.colors import LinearSegmentedColormap

white_viridis = LinearSegmentedColormap.from_list(
    "white_viridis",
    [
        (0, "#ffffff"),
        (1e-20, "#ffffff"),
        (0.2, "#404388"),
        (0.4, "#2a788e"),
        (0.6, "#21a784"),
        (0.8, "#78d151"),
        (1, "#fde624"),
    ],
    N=256,
)
EC = np.array([45, 39])  # range of x and y in cm

TRUE_COLOR = "xkcd:royal blue"
CURRENT_POINT_COLOR = "red"
TRUE_LINE_COLOR = "xkcd:royal blue"
PREDICTED_COLOR = "xkcd:dandelion"
CURRENT_PREDICTED_POINT_COLOR = "xkcd:peach"
PREDICTED_LINE_COLOR = "xkcd:bluey grey"

SHOCK_COLOR = "xkcd:crimson"
SAFE_COLOR = "xkcd:deep blue"
SHOCK_COLOR_PREDICTED = "xkcd:pale sky blue"
SAFE_COLOR_PREDICTED = "xkcd:cornflower"
MIDDLE_COLOR = "xkcd:silver"
SHOCK_CENTER_COLOR = "xkcd:warm pink"
SAFE_CENTER_COLOR = "xkcd:steel blue"
SHOCK_CENTER_PREDICTED = "xkcd:light rose"
MIDDLE_COLOR_PREDICTED = "xkcd:light light blue"
SAFE_CENTER_PREDICTED = "xkcd:soft blue"

SHOCKFAR_COLOR = "xkcd:dusty rose"
SHOCKFAR_COLOR_PREDICTED = "xkcd:very light pink"
SAFEFAR_COLOR = "xkcd:blue grey"
SAFEFAR_COLOR_PREDICTED = "xkcd:pale sky blue"


FREEZING_POINTS_COLOR = "xkcd:light blue"
FREEZING_LINE_COLOR = "xkcd:light blue"
RIPPLES_COLOR = "xkcd:greenish turquoise"
ALL_STIMS_COLOR = "xkcd:pale pink"

COLORMAP = cmc.buda
PREDICTED_CMAP = cmc.imola

ALPHA_TRAIL_LINE = 0.6
ALPHA_TRAIL_POINTS = 1
ALPHA_DELTA_LINE = 0.6
BINARY_COLORS = None
HLINES = None
VLINES = None
REMOVE_TICKS = True
WITH_REF_BG = True
DELTA_COLOR = "xkcd:vivid purple"
DELTA_COLOR_FORWARD = "xkcd:electric green"
DELTA_COLOR_REVERSE = "xkcd:gray"
MAX_NUM_STARS = 5

GROUPS_PALETTE = {
    "MFB": "xkcd:green",
    "PAG": "xkcd:red",
    "WeirdPAG": "xkcd:purple",
    "Novel": "xkcd:blue",
    "Known": "xkcd:grey",
    "Reversal": "xkcd:orange",
}

EPOCHS_PALETTE = {
    "pre_sleep": "xkcd:light gray",
    "pre_sleep_sws": "xkcd:gray",
    "pre": "xkcd:light blue",
    "hab": "xkcd:dark blue",
    "cond": "red",
    "post": "black",
    "post_sleep": "xkcd:light green",
    "post_sleep_sws": "xkcd:green",
    "post_sleep_rem": "xkcd:purple",
    "pre_sleep_rem": "xkcd:purple",
}


# Helper function to get significance stars based on p-value
def get_pvalue_stars(p_value):
    """Returns significance stars based on p-value thresholds."""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return None  # Return None for non-significant
