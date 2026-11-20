# saving path
FOLDER_NAME = 'ariadne1_ground_truth_critic'
model_path = f'model/{FOLDER_NAME}'
train_path = f'train/{FOLDER_NAME}'
gifs_path = f'gifs/{FOLDER_NAME}'

# save training data
SUMMARY_WINDOW = 32  # how many training steps before writing data to tensorboard
LOAD_MODEL = False  # do you want to load the model trained before
SAVE_IMG_GAP = 100  # how many episodes before saving a gif

# maps: list of (directory, downsample). Upstream dungeon maps need downsample 2 (0.2 -> 0.4 m);
# CogniPlan maps are 250x250 at 0.4 m -> downsample 1. Never put maps_eval here (eval only).
EXPLORATION_MAPS = '../datasets/exploration_maps'
MAP_DIRS = [('maps', 2)]
EVAL_MAP_DIRS = [(f'{EXPLORATION_MAPS}/maps_eval/{k}', 1) for k in ('room', 'tunnel', 'outdoor')]

# navigator outcome model (step 5). False = upstream behaviour (teleport, navigation always succeeds)
NAV_OUTCOME_MODEL = False
NAV_OUTCOME_JSON = None  # path to fitted coefficients (step 3); None = placeholder nav_outcome.DEFAULT_COEFFS
BLOCKED_TTL = 10         # steps a blocked edge stays masked
FAIL_PENALTY = 0.5       # reward penalty per blocked navigation call
NAV_OUTCOME_EXTRAPOLATE = False  # False: clamp hop features to the fitted ranges (_meta.feature_ranges)

# map and planning resolution
CELL_SIZE = 0.4  # meter, your map resolution
NODE_RESOLUTION = 4.0  # meter, your node resolution
FRONTIER_CELL_SIZE = 2 * CELL_SIZE  # do you want to downsample the frontiers

# map representation
FREE = 255  # value of free cells in the map
OCCUPIED = 1  # value of obstacle cells in the map
UNKNOWN = 127  # value of unknown cells in the map

# sensor and utility range
SENSOR_RANGE = 16  # meter
UTILITY_RANGE = 0.8 * SENSOR_RANGE  # consider frontiers within this range as observable
MIN_UTILITY = 2  # ignore the utility if observable frontiers are less than this value

# updating map range w.r.t the robot
UPDATING_MAP_SIZE = 4 * SENSOR_RANGE + 4 * NODE_RESOLUTION  # nodes outside this range will not be affected by current measurements

# training parameters
MAX_TRAIN_EPISODES = 0  # >0: stop (and save) after this many new episodes in this run; 0 = run forever
MAX_EPISODE_STEP = 128
REPLAY_SIZE = 10000
MINIMUM_BUFFER_SIZE = 2000
BATCH_SIZE = 128
LR = 1e-5
GAMMA = 1
NUM_META_AGENT = 16  # how many threads does your CPU have

# network parameters
NODE_INPUT_DIM = 4
EMBEDDING_DIM = 128

# Graph parameters
K_SIZE = 25  # the number of neighboring nodes, fixed
NODE_PADDING_SIZE = 360  # the number of nodes will be padded to this value, need it for batch training

# GPU usage
USE_GPU = False  # do you want to collect training data using GPUs (better not)
USE_GPU_GLOBAL = True  # do you want to train the network using GPUs
NUM_GPU = 0  # 0 unless you want to collect data using GPUs


# ---------------------------------------------------------------------------------------------
# Overrides without editing this file: EXPL_PARAMS='{"NUM_META_AGENT": 2, ...}' or
# EXPL_PARAMS=path/to/config.json. Read via the environment so Ray workers (separate processes)
# get the same values. Derived values (paths, ranges) are recomputed afterwards.
import json as _json
import os as _os

_raw = _os.environ.get('EXPL_PARAMS')
if _raw:
    _cfg = _json.load(open(_raw)) if _os.path.isfile(_raw) else _json.loads(_raw)
    _unknown = [k for k in _cfg if k not in globals()]
    assert not _unknown, f'EXPL_PARAMS: unknown parameters {_unknown}'
    for _k, _v in _cfg.items():
        if _k in ('MAP_DIRS', 'EVAL_MAP_DIRS'):
            _v = [tuple(d) for d in _v]
        globals()[_k] = _v
    model_path = f'model/{FOLDER_NAME}'
    train_path = f'train/{FOLDER_NAME}'
    gifs_path = f'gifs/{FOLDER_NAME}'
    UTILITY_RANGE = 0.8 * SENSOR_RANGE
    UPDATING_MAP_SIZE = 4 * SENSOR_RANGE + 4 * NODE_RESOLUTION
