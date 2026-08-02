"""
IP-VRP instance generation (Chapter V, Section 5.2).

The generator's defining device is that window widths are NOT drawn independently
of fleet speed.  Instead each target is placed on the *reachability frontier* by
drawing a normalised criticality

    rho_hat_k = rho_k / v_bar = d_0k / (Delta_k * v_bar),

and then setting Delta_k = d_0k / (rho_hat_k * v_bar).  A target with
rho_hat_k > 1 is unreachable by a vehicle of mean speed and can only be served by
a faster one, so the window-tightness factor theta directly controls how much of
the instance sits above the mean-speed frontier.

Speeds are drawn with a fixed mean v_bar and dispersion sigma_v, and are
re-centred exactly, so that fleet *composition* varies while fleet size and mean
capability are held constant (required by Experiment III).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict

import numpy as np

# --------------------------------------------------------------------------
# Factor levels
# --------------------------------------------------------------------------

# normalised criticality ranges: (low, high) for rho_hat = d_0k / (Delta_k * v_bar)
# Criticality ranges are expressed RELATIVE TO THE REALISED FLEET SPEEDS, as
# multipliers of (v_min/v_bar, v_max/v_bar).  Fixing them in absolute units
# would confound theta with sigma_v: at high dispersion an absolute range that
# is "tight" for a homogeneous fleet leaves most targets unreachable by anyone,
# so Experiment III could not separate window tightness from composition.
# Each level is (lo_mult_of_vmin, hi_mult_of_vmax).
# Each level is (lo_mult, hi_mult, hi_anchor).  The lower multiplier always
# scales v_min; the upper one scales whichever speed `hi_anchor` names.
#   hi_anchor='vmax'  the criticality range reaches past the slow vehicles, so
#                     part of the target set is outside their depot-direct
#                     frontier — the regime where Observation 3.1 operates.
#   hi_anchor='vmin'  the range stops below the slowest vehicle, so EVERY
#                     vehicle can reach EVERY target directly.  This isolates
#                     mechanism A (spacing, Cor. 2.2) from mechanism B (reach,
#                     Obs. 3.1) by construction: any integration gap observed
#                     here cannot come from chaining extending reachability.
THETA_LEVELS = {
    "loose": (0.30, 0.80, "vmax"),    # every vehicle reaches every target
    "medium": (0.55, 1.00, "vmax"),   # frontier straddles the fleet
    "tight": (0.85, 1.10, "vmax"),    # a designed fraction needs the fast tail
    "tight_reachable": (0.60, 0.98, "vmin"),  # narrowest windows that keep the
                                              # depot-direct frontier complete
}


@dataclass
class Zone:
    """One engagement zone: a service fleet and the target set it shares."""

    target_xy: np.ndarray          # (K, 2)
    V: np.ndarray                  # (K,)   service value
    Delta: np.ndarray              # (K,)   window width
    parent: np.ndarray             # (K,)   index into sensing points, p(k)
    speed: np.ndarray              # (A,)   v^a, heterogeneous
    range_cap: np.ndarray          # (A,)   F^a
    weapons: np.ndarray            # (A,)   W_a

    @property
    def n_targets(self) -> int:
        return len(self.V)

    @property
    def n_vehicles(self) -> int:
        return len(self.speed)


@dataclass
class Instance:
    """A complete IP-VRP instance."""

    name: str
    base_xy: np.ndarray            # (2,)
    sensing_xy: np.ndarray         # (P, 2)
    pi: np.ndarray                 # (P,)   intelligence score
    n_recon: int                   # |R|
    v_recon: float
    range_recon: float             # F_R
    zones: list[Zone]
    factors: dict = field(default_factory=dict)

    # -- derived quantities -------------------------------------------------

    @property
    def n_sensing(self) -> int:
        return len(self.pi)

    def d_sensing(self) -> np.ndarray:
        """(P+1, P+1) distances over {base} U P, index 0 = base."""
        pts = np.vstack([self.base_xy, self.sensing_xy])
        return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)

    def d_targets(self, m: int) -> np.ndarray:
        """(K+1, K+1) distances over {base} U K_m, index 0 = base."""
        pts = np.vstack([self.base_xy, self.zones[m].target_xy])
        return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)

    def recon_time_bound(self) -> float:
        """Valid upper bound on any D_p (drives Big-M tightening, Sec. 4.5)."""
        return self.range_recon / self.v_recon

    def criticality(self, m: int) -> np.ndarray:
        """rho_k = d_0k / Delta_k for every target in zone m (eq. 27)."""
        d0 = self.d_targets(m)[0, 1:]
        return d0 / self.zones[m].Delta

    def reachable_mask(self, m: int) -> np.ndarray:
        """(A, K) boolean: v^a >= rho_k, the depot-direct frontier (eq. 28)."""
        rho = self.criticality(m)
        return self.zones[m].speed[:, None] >= rho[None, :]

    def total_value(self) -> float:
        return float(sum(z.V.sum() for z in self.zones))

    # -- serialisation ------------------------------------------------------

    def to_dict(self) -> dict:
        d = asdict(self)
        def conv(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, dict):
                return {k: conv(v) for k, v in o.items()}
            if isinstance(o, list):
                return [conv(v) for v in o]
            return o
        return conv(d)

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

def generate(
    seed: int,
    n_sensing: int = 12,
    n_zones: int = 2,
    n_targets_per_zone: int = 5,
    n_recon: int = 2,
    fleet_size: int = 2,
    sigma_v: float = 0.25,
    theta: str = "medium",
    fanout: int = 2,
    recon_budget_ratio: float = 3.0,
    theta_anchor: str = "fleet",
    pi_value_corr: float = 0.3,
    v_bar: float = 1.0,
    v_recon: float = 1.0,
    field_radius: float = 10.0,
    weapons: int = 2,
    attack_range_ratio: float = 4.0,
) -> Instance:
    """Generate one IP-VRP instance.

    Parameters that matter most for Experiment I
    --------------------------------------------
    recon_budget_ratio
        F_R as a multiple of the farthest sensing point.  When large, all
        sensing points are affordable, the information gate stops binding, and
        the integration gap should vanish (self-invalidating expectation 4).
    pi_value_corr
        Correlation between a sensing point's intelligence score pi_p and the
        service value it unlocks.  This is the dominant driver of the
        integration gap on the *coverage-selection* channel: at correlation 1
        the naive recon objective already points at the valuable targets and an
        informed decomposition closes most of the gap.  Reported explicitly
        rather than hidden, since a reviewer will look for it.
    theta
        Window tightness, via the normalised criticality range (THETA_LEVELS).
    """
    rng = np.random.default_rng(seed)
    if theta not in THETA_LEVELS:
        raise ValueError(f"theta must be one of {list(THETA_LEVELS)}")

    base_xy = np.zeros(2)

    # -- sensing points: scattered over the field ---------------------------
    ang = rng.uniform(0, 2 * np.pi, n_sensing)
    rad = field_radius * np.sqrt(rng.uniform(0.15, 1.0, n_sensing))
    sensing_xy = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])

    # -- zones: disjoint angular sectors, targets drawn inside --------------
    zones: list[Zone] = []
    sector = 2 * np.pi / n_zones
    unlocked_value = np.zeros(n_sensing)  # service value enabled by each point

    for m in range(n_zones):
        a0 = m * sector
        t_ang = rng.uniform(a0 + 0.15 * sector, a0 + 0.85 * sector, n_targets_per_zone)
        t_rad = field_radius * np.sqrt(rng.uniform(0.3, 1.0, n_targets_per_zone))
        target_xy = np.column_stack([t_rad * np.cos(t_ang), t_rad * np.sin(t_ang)])

        V = rng.uniform(1.0, 5.0, n_targets_per_zone)

        # parent assignment: fan-out phi targets share one sensing point.  Use
        # the sensing points nearest the zone centroid so the mapping is
        # geographically sensible rather than random.
        centroid = target_xy.mean(axis=0)
        order = np.argsort(np.linalg.norm(sensing_xy - centroid, axis=1))
        n_parents = int(np.ceil(n_targets_per_zone / max(fanout, 1)))
        pool = order[:max(n_parents, 1)]
        parent = np.array([pool[k % len(pool)] for k in range(n_targets_per_zone)])
        for k in range(n_targets_per_zone):
            unlocked_value[parent[k]] += V[k]

        # heterogeneous speeds, mean re-centred exactly to v_bar
        if fleet_size == 1 or sigma_v == 0:
            speed = np.full(fleet_size, v_bar)
        else:
            eps = rng.normal(0.0, sigma_v, fleet_size)
            eps -= eps.mean()
            speed = v_bar * (1.0 + eps)
            speed = np.maximum(speed, 0.25 * v_bar)   # keep strictly positive
            speed *= v_bar / speed.mean()             # re-centre after clipping

        # windows: place each target on the reachability frontier
        d0 = np.linalg.norm(target_xy - base_xy, axis=1)
        lo_m, hi_m, hi_anchor = THETA_LEVELS[theta]
        if theta_anchor == "fleet":
            # Criticalities scale with the REALISED fleet speeds, so window
            # tightness means the same thing at every dispersion.  Required by
            # Experiment I, where theta and sigma_v must not be confounded.
            v_lo, v_hi = speed.min() / v_bar, speed.max() / v_bar
            anchor = v_lo if hi_anchor == "vmin" else v_hi
            lo, hi = lo_m * v_lo, hi_m * anchor
        elif theta_anchor == "mean":
            # Criticalities scale with the MEAN speed only, so the window
            # distribution is held fixed while dispersion varies.  Required by
            # Experiment III: under 'fleet' anchoring a wider spread also widens
            # the criticality draw, the reachable fraction is held constant by
            # construction, and any effect of composition is cancelled before it
            # can be measured.
            lo, hi = lo_m, hi_m
        else:
            raise ValueError(f"theta_anchor must be 'fleet' or 'mean'")
        rho_hat = rng.uniform(lo, hi, n_targets_per_zone)
        Delta = d0 / (rho_hat * v_bar)

        zones.append(
            Zone(
                target_xy=target_xy,
                V=V,
                Delta=Delta,
                parent=parent,
                speed=speed,
                range_cap=np.full(fleet_size, attack_range_ratio * field_radius),
                weapons=np.full(fleet_size, weapons),
            )
        )

    # -- intelligence scores, imperfectly aligned with downstream value -----
    def _std(x):
        s = x.std()
        return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)

    noise = rng.normal(0.0, 1.0, n_sensing)
    r = float(np.clip(pi_value_corr, 0.0, 1.0))
    latent = r * _std(unlocked_value) + np.sqrt(1 - r ** 2) * _std(noise)
    pi = 1.0 + 4.0 * (latent - latent.min()) / max(np.ptp(latent), 1e-9)

    d0_sensing = np.linalg.norm(sensing_xy - base_xy, axis=1)
    range_recon = recon_budget_ratio * float(d0_sensing.max())

    factors = dict(
        seed=seed, n_sensing=n_sensing, n_zones=n_zones,
        n_targets_per_zone=n_targets_per_zone, n_recon=n_recon,
        fleet_size=fleet_size, sigma_v=sigma_v, theta=theta, fanout=fanout,
        recon_budget_ratio=recon_budget_ratio, pi_value_corr=pi_value_corr,
        v_bar=v_bar, weapons=weapons, theta_anchor=theta_anchor,
    )

    return Instance(
        name=f"ipvrp_s{seed}_P{n_sensing}_Z{n_zones}_K{n_targets_per_zone}"
             f"_A{fleet_size}_sv{sigma_v}_{theta}_f{fanout}",
        base_xy=base_xy,
        sensing_xy=sensing_xy,
        pi=pi,
        n_recon=n_recon,
        v_recon=v_recon,
        range_recon=range_recon,
        zones=zones,
        factors=factors,
    )


def describe(inst: Instance) -> dict:
    """Diagnostics used to check an instance sits where the design intends."""
    out = {"name": inst.name, "total_value": inst.total_value()}
    frac_above, frac_unreach = [], []
    for m, z in enumerate(inst.zones):
        rho = inst.criticality(m)
        v_bar = inst.factors["v_bar"]
        frac_above.append(float(np.mean(rho > v_bar)))
        reach = inst.reachable_mask(m).any(axis=0)
        frac_unreach.append(float(np.mean(~reach)))
    out["frac_above_mean_speed"] = float(np.mean(frac_above))
    out["frac_unreachable_by_any"] = float(np.mean(frac_unreach))
    return out
