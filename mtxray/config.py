"""Dataset + split configuration.

Values come from MTNeuro's `MTNeuro/taskconfig/task2_2D_4class.json`
(https://github.com/MTNeuro/MTNeuro). Coordinates are BossDB voxel indices
(resolution level 0, 1.17 um isotropic). Ranges are half-open [start, stop).
"""

IMAGE_URI = "bossdb://prasad/prasad2020/image"
LABEL_URI = "bossdb://prasad/prasad_analysis/pixel_labels"
BOSS_CONFIG = {"protocol": "https", "host": "api.bossdb.io", "token": "public"}

CLASS_NAMES = ["background", "vessel", "cell", "axon"]
NUM_CLASSES = len(CLASS_NAMES)

# (y_range, x_range) for each 256x256 brain-region crop
REGIONS = {
    "cortex":   ((900, 1156), (4600, 4856)),
    "striatum": ((500, 756),  (3700, 3956)),
    "vp":       ((850, 1106), (3063, 3319)),   # ventral pallidum
    "zi":       ((650, 906),  (1543, 1799)),   # zona incerta
}

# Region sets. The MTNeuro paper's 4-class benchmark drops ZI ("axons in this
# region are difficult to distinguish accurately for even human annotators").
REGION_SETS = {
    "noZI": ["cortex", "striatum", "vp"],
    "all":  ["cortex", "striatum", "vp", "zi"],
}
DEFAULT_REGION_SET = "noZI"

Z_RANGE = (110, 471)  # full labeled z extent we download

# Contiguous slab splits along z.
#  - "mtneuro": the exact ranges from the MTNeuro config (only ~1 slice gap
#    between train and val, 10-slice gap between val and test).
#  - "buffered": our default; a 10-slice buffer on BOTH boundaries so no
#    structure seen in training is cut by an evaluation slice.
SPLITS = {
    "mtneuro":  {"train": (110, 380), "val": (380, 410), "test": (420, 471)},
    "buffered": {"train": (110, 370), "val": (380, 410), "test": (420, 471)},
}
DEFAULT_SPLIT = "buffered"

DATA_DIR = "data"
RUNS_DIR = "runs"
