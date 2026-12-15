"""Convert the POPI 4D CT patients (MedPhys11, one folder of mhd/ and pts/ per
patient) to the generic format, one folder per case:

    case<N>/image.nii.gz                   4D, phases 00..90 as frames 0..9, HU
    case<N>/mask/<frame>.nii.gz            lungmask R231 (1 right, 2 left lung)
    case<N>/landmarks/extreme/<frame>.csv  landmarks of frame 0 and the exhale frame
    case<N>/landmarks/sampled/<frame>.csv  landmarks of every frame that has them

POPI's landmarks are physical points in the images' own (mhd) coordinates and
are kept as they are. Cases 1-3 have landmarks on every phase, cases 4-6 on
phases 00 and 50 only, so they have no sampled landmarks.

Usage: uv run --group prepare python -m experiments.prepare.popi <popi_dir> <out_dir>
"""

# System
import pathlib as pl
import sys

# Third Party
import lungmask.mask
import numpy as np
import SimpleITK as sitk

# Internal
import experiments.prepare.dirlab as prepare_dirlab
from ftidir import io

# Folder of each case and its exhale frame, as listed by POPI
CASES = {
    1: ("bl", 6),
    2: ("ng", 5),
    3: ("dx", 5),
    4: ("gt", 5),
    5: ("mm2", 5),
    6: ("bh", 5),
}
FRAMES = 10


def read_popi_landmarks(path: pl.Path) -> np.ndarray:
    """xyz physical points, one landmark per line."""
    return np.loadtxt(path, ndmin=2)


def landmark_frames(pts_dir: pl.Path) -> list[int]:
    return sorted(int(path.stem) // 10 for path in pts_dir.glob("*.pts"))


def prepare_case(patient_dir: pl.Path, case: int, out_dir: pl.Path, inferer):
    _, exhale = CASES[case]
    case_dir = out_dir / f"case{case}"
    paths = [patient_dir / "mhd" / f"{frame * 10:02d}.mhd" for frame in range(FRAMES)]
    frames = [io.read_image(path) for path in paths]
    frames = [frame.with_array(frame.array.astype(np.int16)) for frame in frames]
    found = landmark_frames(patient_dir / "pts")
    if not {0, exhale} <= set(found):
        raise ValueError(f"{patient_dir} lacks the landmarks of frames 0 and {exhale}")
    kinds = {"extreme": [0, exhale], "sampled": found if len(found) > 2 else []}
    for kind, kind_frames in kinds.items():
        if not kind_frames:
            continue
        (case_dir / "landmarks" / kind).mkdir(parents=True, exist_ok=True)
        for frame in kind_frames:
            io.write_landmarks(
                case_dir / "landmarks" / kind / f"{frame}.csv",
                read_popi_landmarks(patient_dir / "pts" / f"{frame * 10:02d}.pts"),
            )
    io.write_image(prepare_dirlab.stack_frames(frames), case_dir / "image.nii.gz")
    (case_dir / "mask").mkdir(exist_ok=True)
    for frame, (image, path) in enumerate(zip(frames, paths, strict=True)):
        lungs = inferer.apply(sitk.ReadImage(str(path))).astype(np.uint8)
        if not lungs.any():
            raise ValueError(f"no lungs found in case {case} frame {frame}")
        io.write_image(image.with_array(lungs), case_dir / "mask" / f"{frame}.nii.gz")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    popi_dir, out_dir = (pl.Path(arg).expanduser() for arg in argv)
    inferer = lungmask.mask.LMInferer(tqdm_disable=True)
    for case, (folder, _) in CASES.items():
        print(f"case {case}", flush=True)
        prepare_case(popi_dir / folder, case, out_dir, inferer)


if __name__ == "__main__":
    main()
