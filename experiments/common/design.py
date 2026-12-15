"""The study's shared facts, without plotting: where its runs are, the
landmark sets, how a pairwise method's time is charged, the greedy selection's
candidates and outcome on DIR-Lab, and the methods compared, with their runs,
labels and colours. The readers, the search and every figure and table take
them from here.
"""

# System
import os
import pathlib as pl

# Folder of the study's runs, as manifests write it (PROJECTS overrides it, as
# in experiments/run_all.sh), and expanded
PROJECTS_TEXT = os.environ.get("PROJECTS", "~/projects/2027-midl")
PROJECTS = pl.Path(PROJECTS_TEXT).expanduser()

# Landmark set and axis label; the greedy selection's criterion is their mean
METRICS = [
    ("extreme", "Direct"),
    ("forward", "Tracked\nForward"),
    ("reverse", "Tracked\nReverse"),
    ("sampled", "Exhalation"),
]
KEYS = [key for key, _ in METRICS]
# POPI also has landmarks on the inhalation phases, which DIR-Lab lacks
LUNG_KEYS = [*KEYS, "inhalation"]
PHASES = 10


def pairs_charged(frame_count: int) -> int:
    """Pairs a pairwise method is charged for, each trained in both
    directions: from the first frame to every other, and the consecutive
    pairs around the cycle not among them; every pair would be
    frame_count * (frame_count - 1) / 2."""
    return 2 * frame_count - 3


# Suffix of each greedy candidate's run directories, its label and its source
CANDIDATES = {
    "schedule_cosine": ("Cosine Schedule", "Temporal-IDIR"),
    "schedule_step_750": ("Step Schedule", "Temporal-IDIR"),
    "position_frequencies_6_anneal_5e-1": ("PE, Annealed", "pTV, RRN"),
    "position_frequencies_6": ("PE", "Temporal-IDIR"),
    "skip_connection": ("Skip Connection", "Temporal-IDIR"),
    "layers_5x512": (r"$5\times512$ Network", "Temporal-IDIR"),
    "output_init_small": ("Output-Weight Init.", "Temporal-IDIR"),
    "frame_weights_6": ("6:1 Phase Weights", "Temporal-IDIR"),
    "chain_1e-2": ("Chain Loss", "Temporal-IDIR"),
    "distance_5e-2": ("Signed Distance", "Temporal-IDIR"),
    "displacement_difference": ("Exact Identity", "New"),
    "cycle_1e-3": ("Cycle Loss", "ccIDIR"),
    "jacobian_targets": ("Jacobian Targets", "New"),
    "jacobian": ("Jacobian Loss", "ccIDIR"),
    "taylor_1": ("Taylor Inference", "Temporal-IDIR"),
}
# The greedy selection's outcome, in order (<dirlab_dir>/greedy.json)
SELECTED = [
    "position_frequencies_6_anneal_5e-1",
    "displacement_difference",
    "schedule_cosine",
]
SEEDS = [42, 43, 44]


def prefix(selected: list[str]) -> str:
    """Run name of the selection, and its candidates' prefix."""
    return "_".join(["ft", *selected])


def seed_runs(selected: list[str]) -> list[str]:
    """Run names of the selection's seeds 42-44."""
    base = prefix(selected)
    stem = "ft_base" if not selected else base
    first = f"{stem}_seed42" if not selected else base
    return [first] + [f"{stem}_seed{seed}" for seed in SEEDS[1:]]


SELECTION = prefix(SELECTED)

FTIDIR = "ftIDIR"
BEFORE_TUNING = "ftIDIR, Before Tuning"
# Variants of a baseline, in its colour with hatching: IDIR with the balanced
# Jacobian loss of its own paper, and Temporal-IDIR without its chain loss
IDIR_JACOBIAN = "IDIR$^\\dagger$"
TEMPORAL_NO_CHAIN = "Temporal-IDIR$^\\dagger$"
HATCHED = [IDIR_JACOBIAN, TEMPORAL_NO_CHAIN]
# Label, run on POPI and cardiac CTA and whether the method trains one network
# per pair, in the order the methods appeared: the baselines, each followed by
# its variant, then the greedy selection before tuning and ftIDIR, the tuned
# setting
METHODS = [
    ("IDIR", "pairwise_idir_bending", True),
    (IDIR_JACOBIAN, "pairwise_idir", True),
    ("ccIDIR", "pairwise_cc", True),
    ("Temporal-IDIR", "temporal_idir_weighted_taylor", False),
    (TEMPORAL_NO_CHAIN, "temporal_idir_weighted_taylor_chain_0", False),
    (BEFORE_TUNING, SELECTION, False),
    (FTIDIR, "ftidir", False),
]
RUNS = {label: run for label, run, _ in METHODS}
PAIRWISE = [label for label, _, pairwise in METHODS if pairwise]
BASELINES = [label for label in RUNS if label not in (FTIDIR, BEFORE_TUNING)]
# The methods of the main text; the selection before tuning is compared with
# ftIDIR in the appendix only
SHOWN = [label for label in RUNS if label != BEFORE_TUNING]
COLORS = {
    "IDIR": "#fdae6b",
    IDIR_JACOBIAN: "#fdae6b",
    "ccIDIR": "#f16913",
    "Temporal-IDIR": "#c2500f",
    TEMPORAL_NO_CHAIN: "#c2500f",
    BEFORE_TUNING: "#6baed6",
    FTIDIR: "#08519c",
}
# Labels shown in figures and tables where they differ from the method's
DISPLAY = {FTIDIR: "ftIDIR (Ours)"}


def display(label: str) -> str:
    return DISPLAY.get(label, label)
