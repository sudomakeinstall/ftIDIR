"""Convert the DIR-Lab 4D CT packs (Case<N>Pack.zip) to the generic format, one
folder per case:

    case<N>/image.nii.gz                   4D, phases T00..T90 as frames 0..9, HU
    case<N>/mask/<frame>.nii.gz            lungmask R231 (1 right, 2 left lung)
    case<N>/landmarks/extreme/<frame>.csv  300 landmarks of frames 0 and 5
    case<N>/landmarks/sampled/<frame>.csv  75 landmarks of frames 0..5

Landmarks are xyz physical (LPS mm) points. Images keep the packs' voxel order,
whose first slice is the most superior, declared by a reversed z direction with
zero origin, and the dimensions and spacings published by DIR-Lab.

Usage: uv run --group prepare python -m experiments.prepare.dirlab \\
         <dirlab_zip_dir> <out_dir>
"""

# System
import pathlib as pl
import re
import sys
import zipfile

# Third Party
import lungmask.mask
import numpy as np

# Internal
from ftidir import io

# Dimensions (z, y, x) and spacings (x, y, z, mm) as published by DIR-Lab.
CASES = {
    1: ((94, 256, 256), (0.97, 0.97, 2.5)),
    2: ((112, 256, 256), (1.16, 1.16, 2.5)),
    3: ((104, 256, 256), (1.15, 1.15, 2.5)),
    4: ((99, 256, 256), (1.13, 1.13, 2.5)),
    5: ((106, 256, 256), (1.10, 1.10, 2.5)),
    6: ((128, 512, 512), (0.97, 0.97, 2.5)),
    7: ((136, 512, 512), (0.97, 0.97, 2.5)),
    8: ((128, 512, 512), (0.97, 0.97, 2.5)),
    9: ((128, 512, 512), (0.97, 0.97, 2.5)),
    10: ((120, 512, 512), (0.97, 0.97, 2.5)),
}
MEMBERS = {
    "images": re.compile(r"/Images/case\d+_T(\d)0[^/]*\.img$"),
    "extreme": re.compile(r"/[Ee]xtremePhases/[^/]*_T(\d)0_xyz\.txt$"),
    "sampled": re.compile(r"/Sampled4D/[^/]*_T(\d)0\.txt$"),
}


def pack_members(names: list[str]) -> dict[str, dict[int, str]]:
    """Archive members of each kind by frame (T00 -> 0, ..., T90 -> 9)."""
    found = {kind: {} for kind in MEMBERS}
    for name in names:
        for kind, pattern in MEMBERS.items():
            match = pattern.search(name)
            if match:
                found[kind][int(match[1])] = name
    return found


def read_raw(data: bytes, shape_zyx) -> np.ndarray:
    """A pack image: little-endian int16 stored as HU + 1024, returned in HU."""
    return (np.frombuffer(data, "<i2").reshape(shape_zyx) - 1024).astype(np.int16)


def read_dirlab_landmarks(text: str) -> np.ndarray:
    """1-based xyz voxel indices, one landmark per line, as 0-based zyx."""
    xyz = np.loadtxt(text.splitlines(), ndmin=2)
    return (xyz - 1)[:, ::-1]


def frame_image(array: np.ndarray, spacing_xyz) -> io.Image:
    return io.Image(
        array=array,
        spacing=np.asarray(spacing_xyz, float),
        origin=np.zeros(3),
        direction=np.diag([1.0, 1.0, -1.0]),
    )


def stack_frames(frames: list[io.Image]) -> io.Image:
    """The frames as one 4D image, with unit spacing and zero origin in t."""
    direction = np.eye(4)
    direction[:3, :3] = frames[0].direction
    return io.Image(
        array=np.stack([frame.array for frame in frames]),
        spacing=np.append(frames[0].spacing, 1.0),
        origin=np.append(frames[0].origin, 0.0),
        direction=direction,
    )


def prepare_case(pack: pl.Path, case: int, out_dir: pl.Path, inferer):
    shape_zyx, spacing_xyz = CASES[case]
    case_dir = out_dir / f"case{case}"
    with zipfile.ZipFile(pack) as archive:
        members = pack_members(archive.namelist())
        if sorted(members["images"]) != list(range(10)):
            raise ValueError(f"{pack} lacks some of the phases T00..T90")
        frames = [
            frame_image(
                read_raw(archive.read(members["images"][frame]), shape_zyx),
                spacing_xyz,
            )
            for frame in range(10)
        ]
        for kind in ["extreme", "sampled"]:
            (case_dir / "landmarks" / kind).mkdir(parents=True, exist_ok=True)
            for frame, name in members[kind].items():
                voxels = read_dirlab_landmarks(archive.read(name).decode())
                io.write_landmarks(
                    case_dir / "landmarks" / kind / f"{frame}.csv",
                    io.voxel_to_physical(frames[frame], voxels),
                )
    io.write_image(stack_frames(frames), case_dir / "image.nii.gz")
    (case_dir / "mask").mkdir(exist_ok=True)
    for frame, image in enumerate(frames):
        lungs = inferer.apply(image.array).astype(np.uint8)
        if not lungs.any():
            raise ValueError(f"no lungs found in case {case} frame {frame}")
        io.write_image(image.with_array(lungs), case_dir / "mask" / f"{frame}.nii.gz")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    zip_dir, out_dir = (pl.Path(arg).expanduser() for arg in argv)
    inferer = lungmask.mask.LMInferer(tqdm_disable=True)
    for case in CASES:
        print(f"case {case}", flush=True)
        prepare_case(zip_dir / f"Case{case}Pack.zip", case, out_dir, inferer)


if __name__ == "__main__":
    main()
