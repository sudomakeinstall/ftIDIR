# System
import pathlib as pl

# Third Party
import numpy as np
import torch as t
import tqdm

# Internal
from ftidir import config, geometry, model, networks
from ftidir.losses import ncc, regularizers


def chain_steps(at: t.Tensor, to: t.Tensor, count: int) -> tuple[t.Tensor, t.Tensor]:
    """One-frame steps from at to to going forward and going backward around
    a cycle of count frames; from a frame to itself, 0 and the whole cycle."""
    forward = (to - at) % count
    return forward, count - forward


def end_distances(direct: t.Tensor, forward: t.Tensor, backward: t.Tensor) -> t.Tensor:
    """Mean distance between each two of the three ends of a point."""

    def distance(a, b):
        return t.mean(t.linalg.vector_norm(a - b, dim=1))

    return (
        distance(direct, forward)
        + distance(direct, backward)
        + distance(forward, backward)
    ) / 3


def sample_frame_indices(
    count: int, points: int, weights: list[float] | None, device
) -> tuple[t.Tensor, t.Tensor]:
    """Independent (at, to) frame indices of each point, drawn uniformly or in
    proportion to weights, with replacement."""
    if weights is None:
        at = t.randint(count, (points,), device=device)
        to = t.randint(count, (points,), device=device)
        return at, to
    if len(weights) != count:
        raise ValueError(f"{len(weights)} frame weights for {count} frames")
    probabilities = t.tensor(weights, dtype=t.float32, device=device)
    at = t.multinomial(probabilities, points, replacement=True)
    to = t.multinomial(probabilities, points, replacement=True)
    return at, to


def group_volumes(group_maps: list[np.ndarray], group_count: int) -> np.ndarray:
    """Voxel count of each group per frame, shape (frames, 1 + groups), with 1
    in column 0 so that points outside every group get ratio 1."""
    volumes = np.ones((len(group_maps), group_count + 1))
    for frame, groups_of in enumerate(group_maps):
        counts = np.bincount(groups_of.ravel(), minlength=group_count + 1)[1:]
        if not counts.all():
            raise ValueError(f"a label group is missing from frame index {frame}")
        volumes[frame, 1:] = counts
    return volumes


class SequenceRegistrator:
    """One time-conditioned INR registering every ordered pair of frames.

    frames -- images on one grid, as zyx tensors
    times -- frame number of each image, the network's time input
    masks -- per-frame masks restricting where points are sampled
    group_maps -- per-frame label group index maps (labels.group_map) whose
        volume ratios become Jacobian targets
    distances -- per-frame signed distance channels (labels.distance_channels),
        for the distance loss
    """

    def __init__(
        self,
        frames: list[t.Tensor],
        times: list[int],
        cfg: config.RegistrationConfig,
        masks: list[np.ndarray] | None = None,
        group_maps: list[np.ndarray] | None = None,
        group_count: int = 0,
        distances: list[np.ndarray] | None = None,
        voxel_size=(1, 1, 1),
        save_folder: pl.Path = pl.Path("output"),
    ):
        if len(frames) < 2:
            raise ValueError("a sequence needs at least two frames")
        if cfg.network.time_period is None:
            raise ValueError(
                "registration.network.time_period is unset; resolve the "
                "experiment with cli.sequence.with_frame_count"
            )
        self.cfg = cfg
        self.device = model.resolve_device(cfg.train.device)
        self.save_folder = pl.Path(save_folder)
        self.save_folder.mkdir(parents=True, exist_ok=True)

        epochs = cfg.train.epochs
        self.loss_list = [0] * epochs
        self.data_loss_list = [0] * epochs
        self.cycle_loss_list = [0] * epochs
        self.chain_loss_list = [0] * epochs
        self.distance_loss_list = [0] * epochs
        self.voxel_size = t.tensor(voxel_size, dtype=t.float32, device=self.device)

        model.use_deterministic_kernels()
        t.manual_seed(cfg.train.seed)
        self.base = model.make_network(cfg.network)
        self.base.to(self.device)
        print(f"Network contains {networks.count_parameters(self.base)} parameters.")
        self.optimizer = t.optim.Adam(self.base.parameters(), lr=cfg.optim.lr)

        self.stack = t.stack(list(frames)).to(self.device)
        self.images = list(self.stack)
        self.shape = self.images[0].shape
        self.times = t.tensor(times, dtype=t.float32, device=self.device)
        masks = masks or [np.ones(self.shape)] * len(frames)
        if cfg.distance.alpha > 0 and distances is None:
            raise ValueError("the distance loss needs distance channels")
        self.distances = []
        if cfg.distance.alpha > 0:
            channels = t.as_tensor(np.stack(distances, 1), device=self.device)
            self.distances = list(channels)
        union = np.any([np.asarray(mask) > 0 for mask in masks], 0)
        self.union_coordinates = geometry.make_masked_coordinate_tensor(
            union, self.device
        )
        if group_maps is None:
            group_maps = [np.zeros(self.shape, np.uint8)] * len(frames)
        self.volumes = t.as_tensor(
            group_volumes(group_maps, group_count), dtype=t.float32, device=self.device
        )
        if cfg.regularization.jacobian_targets:
            self.union_groups = t.as_tensor(
                np.stack([groups_of.ravel()[union.ravel()] for groups_of in group_maps])
            ).to(self.device)

    def displacement(self, coords, t_at, t_to):
        net = self.cfg.network
        return networks.time_pair_displacement(
            self.base,
            coords,
            t_at,
            t_to,
            net.time_period,
            net.time_omega,
            net.displacement == "direct",
        )

    def sample_points(self):
        """Points of the union of the masks, each with its own frame pair drawn
        with replacement, and Jacobian targets (V_to / V_at of the point's label
        group in its source frame, 1 without targets)."""
        count = len(self.images)
        available = self.union_coordinates.shape[0]
        indices = geometry.sample_indices(
            available, self.cfg.train.batch_size, self.device
        )
        coords = self.union_coordinates[indices]
        at, to = sample_frame_indices(
            count, len(coords), self.cfg.train.frame_weights, self.device
        )
        targets = t.ones(len(coords), device=self.device)
        if self.cfg.regularization.jacobian_targets:
            groups = self.union_groups[at, indices].long()
            targets = self.volumes[to, groups] / self.volumes[at, groups]
        return coords, at, to, targets

    def path_error(self, coords, warped, t_via, t_to, direct=None):
        """End of the path coords -> warped (at t_via) -> t_to, minus the end
        of the direct displacement to t_to; without one, the path is a round
        trip and the error is the cycle error."""
        end = warped + self.displacement(warped, t_via, t_to)
        return end - (coords if direct is None else coords + direct)

    def path_loss(self, error):
        """Mean squared path error in mm; doubled to match the pair model's two
        directions."""
        error = geometry.coorddiffs_to_voxels(error, self.shape) * self.voxel_size
        return 2 * t.mean(t.square(error))

    def chain_end(self, coords, at, steps, step):
        """Each point moved one frame at a time, steps[i] times in direction
        step (+1 or -1) from frame at[i]."""
        count = len(self.images)
        end = coords
        for i in range(int(steps.max())):
            active = steps > i
            frame = (at[active] + step * i) % count
            u = self.displacement(
                end[active],
                self.times[frame],
                self.times[(frame + step) % count],
            )
            end = end.index_put((active,), end[active] + u)
        return end

    def chain_loss(self, coords, warped, at, to):
        """end_distances of the direct ends against both chains' ends; doubled to
        match the pair model's two directions."""
        forward, backward = chain_steps(at, to, len(self.images))
        return 2 * end_distances(
            warped,
            self.chain_end(coords, at, forward, 1),
            self.chain_end(coords, at, backward, -1),
        )

    def distance_loss(self, coords, warped, at, to):
        """Mean over the channels of the MSE between the target frames'
        distances at the warped points and the source frames' at the points;
        doubled to match the pair model's two directions."""
        loss = 0
        for channel in self.distances:
            loss = loss + t.nn.functional.mse_loss(
                geometry.sample_frames(channel, to, warped),
                geometry.sample_frames(channel, at, coords),
            )
        return 2 * loss / len(self.distances)

    def training_iteration(self, epoch):
        cycle = self.cfg.cycle
        reg = self.cfg.regularization
        epochs = self.cfg.train.epochs

        self.base.train()
        anneal = self.cfg.network.position_anneal
        if anneal:
            self.base.encoding_progress = min(epoch / (anneal * epochs), 1.0)
        coords, at, to, targets = self.sample_points()
        coords = coords.requires_grad_(True)
        t_at, t_to = self.times[at], self.times[to]
        u = self.displacement(coords, t_at, t_to)
        warped = coords + u

        moved = geometry.sample_frames(self.stack, to, warped)
        fixed = geometry.sample_frames(self.stack, at, coords)
        # Doubled to match the pair model's two directions, so losses and alphas
        # compare.
        loss = 2 * ncc.loss(moved, fixed)
        self.data_loss_list[epoch] = loss.detach().cpu().numpy()

        distance = self.cfg.distance
        if distance.alpha > 0:
            distance_loss = self.distance_loss(coords, warped, at, to)
            loss = loss + distance.alpha * distance_loss
            self.distance_loss_list[epoch] = distance_loss.detach().cpu().numpy()

        if cycle.alpha > 0:
            cycle_loss = self.path_loss(self.path_error(coords, warped, t_to, t_at))
            if alpha := model.scheduled_alpha(cycle, epoch, epochs):
                loss = loss + alpha * cycle_loss
            self.cycle_loss_list[epoch] = cycle_loss.detach().cpu().numpy()

        chain = self.cfg.chain
        if chain.alpha > 0:
            chain_loss = self.chain_loss(coords, warped, at, to)
            if alpha := model.scheduled_alpha(chain, epoch, epochs):
                loss = loss + alpha * chain_loss
            self.chain_loss_list[epoch] = chain_loss.detach().cpu().numpy()

        if reg.jacobian and reg.alpha_jacobian > 0:
            loss = loss + reg.alpha_jacobian * 2 * (
                regularizers.targeted_jacobian_loss(coords, u, targets)
            )

        self.optimizer.zero_grad()
        loss.backward()
        model.schedule_learning_rate(self.optimizer, self.cfg.optim, epoch, epochs)
        self.optimizer.step()
        self.loss_list[epoch] = loss.detach().cpu().numpy()

    def fit(self):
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
        for name, term, losses in [
            ("cycle_loss", self.cfg.cycle, self.cycle_loss_list),
            ("chain_loss", self.cfg.chain, self.chain_loss_list),
            ("distance_loss", self.cfg.distance, self.distance_loss_list),
        ]:
            if term.alpha > 0:
                curves[name] = losses
        return curves

    def save_losses(self):
        model.write_losses(self.save_folder, self.loss_curves())

    def save_networks(self):
        """Save the network to save_folder/model.SEQUENCE_NETWORK, as the
        state of a time-encoded field of it (model.make_field)."""
        field = model.make_field(self.cfg.network, 0, 0, self.base)
        t.save(field.state_dict(), self.save_folder / model.SEQUENCE_NETWORK)
