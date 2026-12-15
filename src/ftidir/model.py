# System
import math
import pathlib as pl

# Third Party
import numpy as np
import torch as t
import tqdm

# Internal
from ftidir import config, geometry, networks
from ftidir.losses import ncc, regularizers


def resolve_device(device):
    if device == "auto":
        return t.device("cuda" if t.cuda.is_available() else "cpu")
    return t.device(device)


def make_network(net: config.NetworkConfig):
    return networks.Siren(
        net.layers,
        net.omega,
        first_fan_in=None if net.position_frequencies else 3,
        position_frequencies=net.position_frequencies,
        skip_connection=net.skip_connection,
        output_scale=1e-3 if net.output_init == "small" else None,
    )


def make_field(net: config.NetworkConfig, at, to, base=None):
    """Displacement from frame at to frame to: with a time encoding, base (a
    new network by default) evaluated at both frames' times; without one, the
    network alone."""
    if base is None:
        base = make_network(net)
    if net.time_encoding != "periodic":
        return base
    return networks.TimePairField(
        base, at, to, net.time_period, net.time_omega, net.displacement == "direct"
    )


def cosine_rate(lr: float, epoch: int, epochs: int) -> float:
    """Learning rate at epoch of a cosine decay from lr at epoch 0 to 0 at
    epochs."""
    return lr * 0.5 * (1 + math.cos(math.pi * epoch / epochs))


def step_rate(lr: float, epoch: int, every: int, gamma: float) -> float:
    """Learning rate at epoch of lr multiplied by gamma every this many epochs."""
    return lr * gamma ** (epoch // every)


def schedule_learning_rate(optimizer, optim: config.OptimConfig, epoch: int, epochs):
    """Set the learning rate of epoch for a cosine or step schedule; constant
    leaves the optimizer untouched."""
    match optim.schedule:
        case "cosine":
            rate = cosine_rate(optim.lr, epoch, epochs)
        case "step":
            rate = step_rate(optim.lr, epoch, optim.step_every, optim.step_gamma)
        case _:
            return
    for group in optimizer.param_groups:
        group["lr"] = rate


def scheduled_alpha(term, epoch: int, epochs: int) -> float:
    """Weight of a loss term at epoch: 0 at the first, then constant or ramped
    linearly from 0."""
    if epoch == 0:
        return 0.0
    return epoch / epochs * term.alpha if term.alpha_ramp else term.alpha


def use_deterministic_kernels():
    """Deterministic cuDNN kernels, without benchmark autotuning."""
    t.backends.cudnn.deterministic = True
    t.backends.cudnn.benchmark = False


def check_pair_training(cfg: config.RegistrationConfig):
    """Stops on settings only a sequence trains."""
    if cfg.network.time_encoding != "none":
        raise ValueError("a time encoding is trained only by a sequence")
    if cfg.regularization.jacobian_targets:
        raise ValueError("jacobian_targets needs a sequence")


class PairRegistrator:
    """Two INRs trained jointly on a source and a target image (van Harten et
    al., 2024): target_to_source moves points of the target to their positions
    in the source, so that the source warps onto the target, and
    source_to_target the reverse, optionally coupled by ccIDIR's cycle loss.
    A time encoding is trained only by a sequence (sequence.SequenceRegistrator);
    inference.pair_networks evaluates such a network on a pair."""

    def __init__(
        self,
        source_image,
        target_image,
        cfg: config.RegistrationConfig,
        target_mask=None,
        source_mask=None,
        voxel_size=(1, 1, 1),
        save_folder: pl.Path = pl.Path("output"),
    ):
        check_pair_training(cfg)
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.save_folder = pl.Path(save_folder)
        self.save_folder.mkdir(parents=True, exist_ok=True)

        steps = cfg.train.epochs
        self.loss_list = [0] * steps
        self.data_loss_list = [0] * steps
        self.cycle_loss_list = [0] * steps
        self.voxel_size = t.tensor(voxel_size, dtype=t.float32, device=self.device)

        use_deterministic_kernels()
        t.manual_seed(cfg.train.seed)
        self.target_to_source = make_network(cfg.network)
        self.source_to_target = make_network(cfg.network)
        print(
            f"Network contains {networks.count_parameters(self.target_to_source)} "
            "trainable parameters."
        )
        self.target_to_source.to(self.device)
        self.source_to_target.to(self.device)
        both = t.nn.ModuleList([self.target_to_source, self.source_to_target])
        self.optimizer = t.optim.Adam(both.parameters(), lr=cfg.optim.lr)

        self.target_image = target_image.to(self.device)
        self.source_image = source_image.to(self.device)
        if target_mask is None:
            target_mask = np.ones(self.target_image.shape)
        if source_mask is None:
            source_mask = np.ones(self.source_image.shape)
        self.target_points = geometry.make_masked_coordinate_tensor(
            target_mask, self.device
        )
        self.source_points = geometry.make_masked_coordinate_tensor(
            source_mask, self.device
        )

    def directions(self) -> dict[str, t.nn.Module]:
        return {
            "target_to_source": self.target_to_source,
            "source_to_target": self.source_to_target,
        }

    def draw_points(self, pool):
        """A training batch of points from pool, differentiable."""
        count = self.cfg.train.batch_size
        chosen = geometry.sample_indices(pool.shape[0], count, self.device)
        return pool[chosen].requires_grad_(True)

    def warp(self, network, points, image):
        """network's displacement at points, where it maps them, and image
        sampled there."""
        displacement = network(points)
        mapped = t.add(displacement, points)
        return displacement, mapped, geometry.sample(image, mapped)

    def training_iteration(self, epoch):
        """One optimizer step on a fresh batch in each direction."""
        cfg = self.cfg
        steps = cfg.train.epochs
        self.target_to_source.train()
        self.source_to_target.train()

        target_points = self.draw_points(self.target_points)
        source_points = self.draw_points(self.source_points)
        target_values = geometry.sample(self.target_image, target_points)
        source_values = geometry.sample(self.source_image, source_points)
        u_ts, mapped_ts, warped_source = self.warp(
            self.target_to_source, target_points, self.source_image
        )
        u_st, mapped_st, warped_target = self.warp(
            self.source_to_target, source_points, self.target_image
        )

        cycling = cfg.cycle.alpha > 0
        if cycling:
            cycle_loss = self.cycle_loss(mapped_ts, mapped_st, u_ts, u_st)

        loss = 0
        loss += ncc.loss(warped_source, target_values)
        loss += ncc.loss(warped_target, source_values)
        self.data_loss_list[epoch] = loss.detach().cpu().numpy()
        if cycling:
            if weight := scheduled_alpha(cfg.cycle, epoch, steps):
                loss += weight * cycle_loss
            self.cycle_loss_list[epoch] = cycle_loss.detach().cpu().numpy()

        reg = cfg.regularization
        directions = [(target_points, u_ts), (source_points, u_st)]
        if reg.jacobian and reg.alpha_jacobian > 0:
            for points, u in directions:
                loss += reg.alpha_jacobian * regularizers.balanced_jacobian_loss(
                    points, u
                )
        if reg.bending and reg.alpha_bending > 0:
            for points, u in directions:
                loss += reg.alpha_bending * regularizers.compute_bending_energy(
                    points, u
                )

        self.optimizer.zero_grad()
        loss.backward()
        schedule_learning_rate(self.optimizer, cfg.optim, epoch, steps)
        self.optimizer.step()
        self.loss_list[epoch] = loss.detach().cpu().numpy()

    def cycle_loss(self, mapped_ts, mapped_st, u_ts, u_st):
        """Mean squared round-trip error in mm: points mapped by one network and
        then by the other should return to where they started, so each
        displacement plus the other network's at its end should vanish."""

        def round_trip_mm(network, mapped, u, shape):
            error = network(mapped) + u
            return geometry.coorddiffs_to_voxels(error, shape) * self.voxel_size

        from_target = round_trip_mm(
            self.source_to_target, mapped_ts, u_ts, self.target_image.shape
        )
        from_source = round_trip_mm(
            self.target_to_source, mapped_st, u_st, self.source_image.shape
        )
        return t.mean(t.square(from_target)) + t.mean(t.square(from_source))

    def fit(self):
        """Train both networks for the configured number of epochs."""
        epochs = self.cfg.train.epochs
        t.manual_seed(self.cfg.train.seed)

        for i in tqdm.tqdm(range(epochs)):
            self.training_iteration(i)

            if i % (max(epochs // 50, 1)) == 0:
                self.save_losses()
        self.save_losses()

        print("loss (start, middle, end)")
        print(self.loss_list[0], self.loss_list[epochs // 2], self.loss_list[-1])

    def loss_curves(self) -> dict[str, list]:
        curves = {"loss": self.loss_list, "data_loss": self.data_loss_list}
        if self.cfg.cycle.alpha > 0:
            curves["cycle_loss"] = self.cycle_loss_list
        return curves

    def save_losses(self):
        write_losses(self.save_folder, self.loss_curves())

    def save_networks(self):
        for direction, network in self.directions().items():
            t.save(
                network.state_dict(), self.save_folder / pair_network_name(direction)
            )


SEQUENCE_NETWORK = "network.pth"
LOSSES = "losses.csv"
# Column order of LOSSES
LOSS_CURVES = ["loss", "data_loss", "cycle_loss", "chain_loss", "distance_loss"]


def pair_network_name(direction: str) -> str:
    """File of a pair run's network of direction (target_to_source or
    source_to_target)."""
    return f"network_{direction}.pth"


def write_losses(folder: pl.Path, curves: dict[str, list]):
    """Each loss curve by epoch as a column of folder/LOSSES."""
    names = [name for name in LOSS_CURVES if name in curves]
    np.savetxt(
        pl.Path(folder) / LOSSES,
        np.column_stack([curves[name] for name in names]),
        delimiter=",",
        header=",".join(names),
        comments="",
    )


def read_losses(folder: pl.Path) -> dict[str, np.ndarray]:
    """The loss curves written by write_losses."""
    path = pl.Path(folder) / LOSSES
    names = path.read_text().splitlines()[0].split(",")
    values = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return dict(zip(names, values.T, strict=True))
