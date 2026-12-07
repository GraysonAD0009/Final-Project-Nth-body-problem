import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Union
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.neighbors import KDTree
from sklearn.cluster import MiniBatchKMeans
import panel as pn
from matplotlib.figure import Figure

pn.extension("plotly")

# Naming conventions may be difficult to keep track up
# Will readjust as needed

# Gravitational Constant, km^3 / (kg * s^2)
G_KM = 6.67430e-20


# Object oriented foundation
class CelestialBody(ABC):
    """Abstract Base Class enforcing the contract for 3D gravitating bodies."""

    def __init__(
        self,
        name: str,
        barycentric_pos_km: tuple[float, float, float],
        mass_kg: float,
        radius_km: float,
    ) -> None:
        """Initialize a celestial body.

        Parameters
        ----------
        name : str
            Name of the celestial body.
        barycentric_pos_km : tuple of float
            Initial 3D barycentric position in kilometers.
        mass_kg : float
            Total mass of the body in kilograms.
        radius_km : float
            Physical radius of the body in kilometers.
        """
        self.name = name
        self.barycentric_pos = np.array(barycentric_pos_km, dtype=np.float64)
        self.base_mass = float(mass_kg)
        self.radius = float(radius_km)
        self.coordinates = np.empty((0, 3), dtype=np.float64)
        self.masses = np.empty(0, dtype=np.float64)

    @abstractmethod
    def sample_interior_masses(
        self,
        n_points: int,
        std_ratio: float,
        mass_multiplier: float,
        seed: int = 42,
    ) -> None:
        """Generate synthetic 3D point masses around the body's position.

        Parameters
        ----------
        n_points : int
            Number of point masses to sample.
        std_ratio : float
            Standard deviation ratio relative to body radius.
        mass_multiplier : float
            Scaling factor applied to base mass.
        seed : int, optional
            Random generator seed, by default 42.
        """
        ...

    @abstractmethod
    def exact_potential_at(self, target_point: np.ndarray) -> float:
        """Compute exact O(N) Newtonian gravitational potential at a 3D point.

        Parameters
        ----------
        target_point : np.ndarray
            Target 3D position vector in kilometers.

        Returns
        -------
        float
            Gravitational potential in km^2 / s^2.
        """
        ...

    # Dunder
    def __len__(self) -> int:
        """Return number of sampled point masses.

        Returns
        -------
        int
            Count of point masses in the body.
        """
        return len(self.masses)

    def __repr__(self) -> str:
        """Return string representation of the celestial body.

        Returns
        -------
        str
            Formatted class summary with name, count, and total mass.
        """
        total_m = np.sum(self.masses) if len(self) > 0 else self.base_mass
        return (
            f"{self.__class__.__name__}('{self.name}', "
            f"n={len(self):,}, mass={total_m:.3e} kg)"
        )

    def __gt__(self, other: "CelestialBody") -> bool:
        """Compare bodies by total active mass.

        Parameters
        ----------
        other : CelestialBody
            Another celestial body to compare against.

        Returns
        -------
        bool
            True if this body has greater active mass than other.
        """
        m_self = np.sum(self.masses) if len(self) > 0 else self.base_mass
        m_other = np.sum(other.masses) if len(other) > 0 else other.base_mass
        return bool(m_self > m_other)

    def __add__(self, other: "CelestialBody") -> "BarycentricEnsemble":
        """Combine planetary bodies into a unified barycentric ensemble via `+`.

        Parameters
        ----------
        other : CelestialBody
            Another celestial body to combine with.

        Returns
        -------
        BarycentricEnsemble
            Combined ensemble of point masses.
        """
        return BarycentricEnsemble.combine(self, other)


class BarycentricEnsemble:
    """Container holding combined 3D coordinates, masses, and body labels."""

    def __init__(
        self,
        coordinates: np.ndarray,
        masses: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        """Initialize a barycentric ensemble.

        Parameters
        ----------
        coordinates : np.ndarray
            Combined (N, 3) array of positions in kilometers.
        masses : np.ndarray
            Combined (N,) array of point masses in kilograms.
        labels : np.ndarray
            Combined (N,) array of source body names.
        """
        self.coordinates = coordinates
        self.masses = masses
        self.labels = labels

    @classmethod
    def combine(
        cls,
        left: Union["CelestialBody", "BarycentricEnsemble"],
        right: Union["CelestialBody", "BarycentricEnsemble"],
    ) -> "BarycentricEnsemble":
        """Merge two bodies or ensembles into a single BarycentricEnsemble.

        Parameters
        ----------
        left : CelestialBody or BarycentricEnsemble
            First body or ensemble.
        right : CelestialBody or BarycentricEnsemble
            Second body or ensemble.

        Returns
        -------
        BarycentricEnsemble
            Merged ensemble containing all coordinates, masses, and labels.
        """
        c1, m1 = left.coordinates, left.masses
        l1 = (
            left.labels
            if isinstance(left, BarycentricEnsemble)
            else np.full(len(left), left.name)
        )

        c2, m2 = right.coordinates, right.masses
        l2 = (
            right.labels
            if isinstance(right, BarycentricEnsemble)
            else np.full(len(right), right.name)
        )

        return cls(
            coordinates=np.vstack([c1, c2]),
            masses=np.concatenate([m1, m2]),
            labels=np.concatenate([l1, l2]),
        )

    def __add__(
        self, other: Union["CelestialBody", "BarycentricEnsemble"]
    ) -> "BarycentricEnsemble":
        """Combine this ensemble with another body or ensemble.

        Parameters
        ----------
        other : CelestialBody or BarycentricEnsemble
            Body or ensemble to append.

        Returns
        -------
        BarycentricEnsemble
            Combined ensemble.
        """
        return BarycentricEnsemble.combine(self, other)

    def __len__(self) -> int:
        """Return total number of point masses in the ensemble.

        Returns
        -------
        int
            Number of point masses.
        """
        return len(self.masses)


# Point Mass Gnerator
class PlanetaryBody(CelestialBody):
    """Concrete planetary body separating physical position/velocity from density."""

    def __init__(
        self,
        name: str,
        barycentric_pos_km: tuple[float, float, float],
        velocity_kms: tuple[float, float, float],
        mass_kg: float,
        radius_km: float,
    ) -> None:
        """Initialize a planetary body with orbital velocity.

        Parameters
        ----------
        name : str
            Name of the planetary body.
        barycentric_pos_km : tuple of float
            Initial 3D barycentric position in kilometers.
        velocity_kms : tuple of float
            Initial 3D orbital velocity in km/s.
        mass_kg : float
            Total mass in kilograms.
        radius_km : float
            Body radius in kilometers.
        """
        super().__init__(name, barycentric_pos_km, mass_kg, radius_km)
        self.velocity = np.array(velocity_kms, dtype=np.float64)
        self.acceleration = np.zeros(3, dtype=np.float64)

    def sample_interior_masses(
        self,
        n_points: int,
        std_ratio: float = 0.45,
        mass_multiplier: float = 1.0,
        seed: int = 42,
    ) -> None:
        """Sample synthetic 3D interior point masses around barycentric_pos.

        Parameters
        ----------
        n_points : int
            Number of interior point masses to generate.
        std_ratio : float, optional
            Gaussian spread relative to radius, by default 0.45.
        mass_multiplier : float, optional
            Factor scaling total mass, by default 1.0.
        seed : int, optional
            Random seed for reproducibility, by default 42.
        """
        rng = np.random.default_rng(seed)
        sigma_km = self.radius * std_ratio

        offsets = rng.normal(loc=0.0, scale=sigma_km, size=(n_points, 3))
        norms = np.linalg.norm(offsets, axis=1, keepdims=True)
        max_r = 3.5 * self.radius
        scale_back = np.where(norms > max_r, max_r / np.maximum(norms, 1e-9), 1.0)
        self.coordinates = self.barycentric_pos + (offsets * scale_back)

        r_norm = np.linalg.norm(offsets * scale_back, axis=1) / max(
            self.radius, 1.0
        )
        raw_weights = np.exp(-0.5 * r_norm) * rng.uniform(
            0.9, 1.1, size=n_points
        )
        total_mass = self.base_mass * mass_multiplier
        self.masses = (raw_weights / np.sum(raw_weights)) * total_mass

    def translate(self, delta_pos_km: np.ndarray) -> None:
        """Move the body center and all its point masses by delta_pos_km.

        Parameters
        ----------
        delta_pos_km : np.ndarray
            3D displacement vector in kilometers.
        """
        self.barycentric_pos = self.barycentric_pos + delta_pos_km
        if len(self.coordinates) > 0:
            self.coordinates = self.coordinates + delta_pos_km

    def exact_potential_at(self, target_point: np.ndarray) -> float:
        """Compute exact Newtonian gravitational potential at target_point.

        Parameters
        ----------
        target_point : np.ndarray
            3D evaluation coordinate in kilometers.

        Returns
        -------
        float
            Gravitational potential in km^2 / s^2.
        """
        diffs = target_point - self.coordinates
        dists = np.maximum(np.linalg.norm(diffs, axis=1), 1.0)
        return float(-np.sum(G_KM * self.masses / dists))


# Scikit learn and KD-Tree
@dataclass
class MultipoleNode:
    """Stores multipole moments (Monopole, Dipole, Quadrupole) for a cluster."""

    center: np.ndarray
    monopole: float
    dipole: np.ndarray
    quadrupole: np.ndarray


class MultipoleGravitySolver:
    """Hybrid solver combining KDTree near-field and multipole far-field."""

    def __init__(
        self,
        ensemble: BarycentricEnsemble,
        n_clusters: int = 24,
        leaf_size: int = 40,
    ) -> None:
        """Initialize the hybrid multipole gravity solver.

        Parameters
        ----------
        ensemble : BarycentricEnsemble
            Ensemble of point masses to index.
        n_clusters : int, optional
            Number of spatial clusters for multipole tree, by default 24.
        leaf_size : int, optional
            Leaf size for KDTree construction, by default 40.
        """
        self.ensemble = ensemble
        self.n_clusters = min(n_clusters, max(1, len(ensemble) // 10))
        self.t_index_start = time.perf_counter()
        self.kdtree = KDTree(
            ensemble.coordinates, leaf_size=leaf_size, metric="euclidean"
        )
        self.kdtree_build_time = time.perf_counter() - self.t_index_start
        self.nodes: list[MultipoleNode] = []

    def build_multipole_tree(self) -> None:
        """Partition point masses into spatial cells and compute multipoles."""
        coords = self.ensemble.coordinates
        masses = self.ensemble.masses

        kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init="auto",
            batch_size=8192,
        )
        cluster_ids = kmeans.fit_predict(coords)
        centroids = kmeans.cluster_centers_

        self.nodes.clear()
        eye3 = np.eye(3)

        for cid in range(self.n_clusters):
            mask = cluster_ids == cid
            if not np.any(mask):
                continue
            pts = coords[mask]
            m = masses[mask]
            r0 = centroids[cid]
            s = pts - r0

            M = float(np.sum(m))
            P = np.sum(m[:, None] * s, axis=0)
            s_sq = np.sum(s ** 2, axis=1)
            weighted_s = m[:, None] * s
            Q = 3.0 * (weighted_s.T @ s) - np.sum(m * s_sq) * eye3

            self.nodes.append(
                MultipoleNode(center=r0, monopole=M, dipole=P, quadrupole=Q)
            )

    def evaluate_multipole(
        self, target_point: np.ndarray, order: int = 2
    ) -> float:
        """Evaluate gravitational potential up to expansion order (0, 1, or 2).

        Parameters
        ----------
        target_point : np.ndarray
            3D target position vector in kilometers.
        order : int, optional
            Maximum multipole expansion order (0, 1, or 2), by default 2.

        Returns
        -------
        float
            Approximated gravitational potential in km^2 / s^2.
        """
        if not self.nodes:
            self.build_multipole_tree()

        potential = 0.0
        for node in self.nodes:
            d_vec = target_point - node.center
            d = max(float(np.linalg.norm(d_vec)), 1.0)

            term0 = -G_KM * node.monopole / d
            potential += term0

            if order >= 1:
                term1 = -G_KM * float(np.dot(node.dipole, d_vec)) / (d ** 3)
                potential += term1

            if order >= 2:
                quad_contract = float(d_vec @ node.quadrupole @ d_vec)
                term2 = -0.5 * G_KM * quad_contract / (d ** 5)
                potential += term2

        return potential

    def evaluate_direct_exact(self, target_point: np.ndarray) -> float:
        """Compute exact O(N) Newtonian potential across all point masses.

        Parameters
        ----------
        target_point : np.ndarray
            3D evaluation coordinate in kilometers.

        Returns
        -------
        float
            Exact gravitational potential in km^2 / s^2.
        """
        diffs = target_point - self.ensemble.coordinates
        dists = np.maximum(np.linalg.norm(diffs, axis=1), 1.0)
        return float(-np.sum(G_KM * self.ensemble.masses / dists))

    def query_kdtree_neighbors(
        self, target_point: np.ndarray, k: int = 25
    ) -> tuple[np.ndarray, np.ndarray]:
        """Use Scikit-learn KDTree to find k nearest point masses.

        Parameters
        ----------
        target_point : np.ndarray
            3D query point in kilometers.
        k : int, optional
            Number of nearest neighbors to return, by default 25.

        Returns
        -------
        tuple of (np.ndarray, np.ndarray)
            Distances (km) and indices of the k nearest point masses.
        """
        k_safe = min(k, len(self.ensemble))
        dists, indices = self.kdtree.query([target_point], k=k_safe)
        return dists[0], indices[0]


# 3D orbital body array
class MultipoleOrbitalSimulator:
    """Integrate 3D orbital motion of the Pluto system using Velocity Verlet."""

    def __init__(self, bodies: list[PlanetaryBody]) -> None:
        """Initialize the orbital simulator.

        Parameters
        ----------
        bodies : list of PlanetaryBody
            List of gravitating bodies in the system.
        """
        self.bodies = bodies
        self.elapsed_days = 0.0
        self.trails: dict[str, list[np.ndarray]] = {
            b.name: [b.barycentric_pos.copy()] for b in bodies
        }
        self._compute_accelerations()

    def _compute_accelerations(self) -> None:
        """Compute net gravitational acceleration using multipole centroids."""
        com_list: list[np.ndarray] = []
        mass_list: list[float] = []
        for b in self.bodies:
            m_tot = float(np.sum(b.masses))
            com = np.average(b.coordinates, axis=0, weights=b.masses)
            com_list.append(com)
            mass_list.append(m_tot)

        com_positions = np.array(com_list, dtype=np.float64)
        total_masses = np.array(mass_list, dtype=np.float64)

        for i, body in enumerate(self.bodies):
            acc = np.zeros(3, dtype=np.float64)
            for j in range(len(self.bodies)):
                if i == j:
                    continue
                r_vec = com_positions[j] - com_positions[i]
                dist = max(float(np.linalg.norm(r_vec)), 10.0)
                acc += G_KM * total_masses[j] * r_vec / (dist ** 3)
            body.acceleration = acc

    def step(self, dt_hours: float = 6.0, substeps: int = 12) -> None:
        """Advance the 3D system forward by `dt_hours` using Velocity Verlet.

        Parameters
        ----------
        dt_hours : float, optional
            Total macro time step in hours, by default 6.0.
        substeps : int, optional
            Number of symplectic integration substeps, by default 12.
        """
        dt_sec = (dt_hours * 3600.0) / substeps

        for _ in range(substeps):
            for b in self.bodies:
                b.velocity += 0.5 * b.acceleration * dt_sec
                b.translate(b.velocity * dt_sec)

            self._compute_accelerations()

            for b in self.bodies:
                b.velocity += 0.5 * b.acceleration * dt_sec

        self.elapsed_days += dt_hours / 24.0
        for b in self.bodies:
            self.trails[b.name].append(b.barycentric_pos.copy())
            if len(self.trails[b.name]) > 80:
                self.trails[b.name].pop(0)


def create_pluto_system(
    total_n: int, std_ratio: float, mass_multiplier: float
) -> list[PlanetaryBody]:
    """Create the Pluto barycentric system with positions and velocities.

    Parameters
    ----------
    total_n : int
        Approximate total number of point masses across all bodies.
    std_ratio : float
        Interior density Gaussian spread relative to radius.
    mass_multiplier : float
        Scaling factor applied to body masses.

    Returns
    -------
    list of PlanetaryBody
        Initialized planetary bodies for Pluto, Charon, and outer moons.
    """
    m_pluto = 1.303e22 * mass_multiplier
    m_charon = 1.586e21 * mass_multiplier
    m_sys = m_pluto + m_charon

    r_pluto = 2035.0
    r_charon = 17536.0
    d_pc = r_pluto + r_charon
    v_pluto = float(np.sqrt(G_KM * m_charon * r_pluto / (d_pc ** 2)))
    v_charon = float(np.sqrt(G_KM * m_pluto * r_charon / (d_pc ** 2)))

    def circ_vel(x: float, y: float) -> tuple[float, float, float]:
        """Compute circular barycentric orbital velocity vector in km/s.

        Parameters
        ----------
        x : float
            X-coordinate relative to barycenter in kilometers.
        y : float
            Y-coordinate relative to barycenter in kilometers.

        Returns
        -------
        tuple of (float, float, float)
            Circular velocity vector (vx, vy, vz) in km/s.
        """
        r = float(np.hypot(x, y))
        v_mag = float(np.sqrt(G_KM * m_sys / r))
        return (-v_mag * (y / r), v_mag * (x / r), 0.0)

    specs: list[
        tuple[
            str,
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
        ]
    ] = [
        ("Pluto", (-r_pluto, 0.0, 0.0), (0.0, -v_pluto, 0.0), 1.303e22, 1188.3),
        ("Charon", (r_charon, 0.0, 0.0), (0.0, v_charon, 0.0), 1.586e21, 606.0),
        (
            "Styx",
            (31000.0, 29500.0, 420.0),
            circ_vel(31000.0, 29500.0),
            7.500e15,
            160.0,
        ),
        (
            "Nix",
            (-24000.0, 42300.0, -650.0),
            circ_vel(-24000.0, 42300.0),
            4.500e16,
            230.0,
        ),
        (
            "Kerberos",
            (-51000.0, -26500.0, 890.0),
            circ_vel(-51000.0, -26500.0),
            1.650e16,
            190.0,
        ),
        (
            "Hydra",
            (45500.0, -46200.0, -1100.0),
            circ_vel(45500.0, -46200.0),
            4.800e16,
            260.0,
        ),
    ]

    weights = np.array([0.45, 0.27, 0.06, 0.08, 0.06, 0.08])
    counts = np.maximum(50, (weights * total_n).astype(int))

    bodies: list[PlanetaryBody] = []
    for idx, (name, pos, vel, mass, rad) in enumerate(specs):
        body = PlanetaryBody(
            name=name,
            barycentric_pos_km=pos,
            velocity_kms=vel,
            mass_kg=mass,
            radius_km=rad,
        )
        body.sample_interior_masses(
            n_points=int(counts[idx]),
            std_ratio=std_ratio,
            mass_multiplier=mass_multiplier,
            seed=100 + idx,
        )
        bodies.append(body)
    return bodies


# Ten millionth nth term, may take a moment to fully run
def run_ten_million_scaling_benchmark() -> list[dict[str, float | int]]:
    """Measure KDTree indexing, multipole solve time, error, and RAM.

    Returns
    -------
    list of dict
        Benchmark metrics across particle counts from 10,000 to 10,000,000.
    """
    probe = np.array([8000.0, 12000.0, 3500.0], dtype=np.float64)
    step_counts = [10_000, 100_000, 1_000_000, 5_000_000, 10_000_000]
    results: list[dict[str, float | int]] = []

    print(
        "\n=== STAGE 7: SCALING BENCHMARK TOWARD n = 10,000,000 ===",
        flush=True,
    )
    print(
        f"{'n Points':>12} | {'KDTree (s)':>10} | {'Multipole (s)':>13} | "
        f"{'Direct (s)':>10} | {'Order-2 Err':>11} | {'Data RAM (MB)':>13}",
        flush=True,
    )
    print("-" * 82, flush=True)

    for n in step_counts:
        bodies = create_pluto_system(
            total_n=n, std_ratio=0.45, mass_multiplier=1.0
        )
        ensemble = bodies[0] + bodies[1]
        for b in bodies[2:]:
            ensemble = ensemble + b

        solver = MultipoleGravitySolver(ensemble, n_clusters=48)
        t_mp0 = time.perf_counter()
        solver.build_multipole_tree()
        phi_mp = solver.evaluate_multipole(probe, order=2)
        t_mp = time.perf_counter() - t_mp0

        t_dir0 = time.perf_counter()
        phi_dir = solver.evaluate_direct_exact(probe)
        t_dir = time.perf_counter() - t_dir0

        rel_err = abs((phi_mp - phi_dir) / phi_dir) * 100.0
        data_mb = (
            ensemble.coordinates.nbytes + ensemble.masses.nbytes
        ) / (1024 ** 2)

        row: dict[str, float | int] = {
            "n": len(ensemble),
            "kdtree_s": solver.kdtree_build_time,
            "multipole_s": t_mp,
            "direct_s": t_dir,
            "error_pct": rel_err,
            "ram_mb": data_mb,
        }
        results.append(row)
        print(
            f"{row['n']:>12,} | {row['kdtree_s']:>10.3f} | "
            f"{row['multipole_s']:>13.3f} | {row['direct_s']:>10.3f} | "
            f"{row['error_pct']:>10.5f}% | {row['ram_mb']:>13.1f}",
            flush=True,
        )
    return results


# Plotly system
class PlutoMultipoleDashboard:
    """Interactive HoloViz Panel UI with Plotly 3D Viewports + 10M Profiler."""

    # Colors can be adjusted for me
    PALETTE = {
        "Pluto": "#d95f02",
        "Charon": "#7570b3",
        "Styx": "#66a61e",
        "Nix": "#1b9e77",
        "Kerberos": "#e6ab02",
        "Hydra": "#e7298a",
    }

    def __init__(self) -> None:
        """Initialize dashboard widgets, simulator state, and tab bindings."""
        self.probe_point = np.array(
            [8000.0, 12000.0, 3500.0], dtype=np.float64
        )

        # Shared System Controls
        self.std_slider = pn.widgets.FloatSlider(
            name="Interior Spread (Std Dev / Radius)",
            start=0.15,
            end=1.50,
            step=0.05,
            value=0.45,
        )
        self.mass_slider = pn.widgets.FloatSlider(
            name="System Mass Multiplier",
            start=0.2,
            end=5.0,
            step=0.2,
            value=1.0,
        )
        self.n_slider = pn.widgets.IntSlider(
            name="Point-Mass Count (n)",
            start=2_000,
            end=100_000,
            step=2_000,
            value=15_000,
        )
        self.order_selector = pn.widgets.RadioButtonGroup(
            name="Multipole Expansion Order",
            options={
                "Order 0 (Monopole)": 0,
                "Order 1 (Dipole)": 1,
                "Order 2 (Quadrupole)": 2,
            },
            value=2,
            button_type="primary",
        )

        # 3D Simulation Controls
        self.sim_player = pn.widgets.Player(
            name="Orbital Playback",
            start=0,
            end=500,
            value=0,
            step=1,
            interval=300,
            loop_policy="loop",
        )
        self.dt_slider = pn.widgets.FloatSlider(
            name="Time Step per Frame (Hours)",
            start=1.0,
            end=24.0,
            step=1.0,
            value=6.0,
        )
        self.reset_btn = pn.widgets.Button(
            name="Reset Orbits", button_type="warning", width=120
        )
        self.reset_btn.on_click(self._reset_simulation)

        # Stage 7 Benchmark Trigger
        self.bench_btn = pn.widgets.Button(
            name="Run 10,000,000-Point Scaling Benchmark",
            button_type="success",
            width=280,
        )

        self.simulator: MultipoleOrbitalSimulator
        self._reset_simulation()

        # Bind Tabs
        self.static_view = pn.bind(
            self._run_and_render,
            std_ratio=self.std_slider,
            mass_mult=self.mass_slider,
            n_points=self.n_slider,
            mp_order=self.order_selector,
        )
        self.sim_view = pn.bind(
            self._step_and_render_orbit,
            frame=self.sim_player,
            dt_hours=self.dt_slider,
        )
        self.bench_view = pn.bind(self._run_10m_tab, self.bench_btn)

    def _reset_simulation(self, event: object = None) -> None:
        """Reset planetary bodies and orbital simulator to initial state.

        Parameters
        ----------
        event : object, optional
            Panel button click event payload, by default None.
        """
        bodies = create_pluto_system(
            total_n=self.n_slider.value,
            std_ratio=self.std_slider.value,
            mass_multiplier=self.mass_slider.value,
        )
        self.simulator = MultipoleOrbitalSimulator(bodies)
        self.sim_player.value = 0

    def _build_plotly_3d_system(
        self,
        bodies: list[PlanetaryBody],
        ensemble: BarycentricEnsemble,
        solver: MultipoleGravitySolver | None = None,
        trails: dict[str, list[np.ndarray]] | None = None,
        title: str = "3D Pluto Barycentric System",
    ) -> go.Figure:
        """Create an interactive mouse-rotatable Plotly 3D scatter figure.

        Parameters
        ----------
        bodies : list of PlanetaryBody
            Planetary bodies in the system.
        ensemble : BarycentricEnsemble
            Combined point-mass ensemble.
        solver : MultipoleGravitySolver or None, optional
            Solver containing multipole cluster centers, by default None.
        trails : dict of str to list of np.ndarray or None, optional
            Historical orbital position trails per body, by default None.
        title : str, optional
            Plot title, by default "3D Pluto Barycentric System".

        Returns
        -------
        go.Figure
            Configured Plotly 3D figure.
        """
        fig = go.Figure()

        rng = np.random.default_rng(42)
        n_total = len(ensemble)
        idx = rng.choice(n_total, size=min(5500, n_total), replace=False)
        coords_sub = ensemble.coordinates[idx]
        labels_sub = ensemble.labels[idx]

        for body in bodies:
            color = self.PALETTE.get(body.name, "#333333")
            mask = labels_sub == body.name
            if np.any(mask):
                fig.add_trace(
                    go.Scatter3d(
                        x=coords_sub[mask, 0],
                        y=coords_sub[mask, 1],
                        z=coords_sub[mask, 2],
                        mode="markers",
                        name=body.name,
                        marker=dict(size=2.5, color=color, opacity=0.65),
                    )
                )
            if trails is not None and body.name in trails:
                tr = np.array(trails[body.name])
                fig.add_trace(
                    go.Scatter3d(
                        x=tr[:, 0],
                        y=tr[:, 1],
                        z=tr[:, 2],
                        mode="lines",
                        name=f"{body.name} Orbit",
                        line=dict(color=color, width=3),
                        showlegend=False,
                    )
                )

        if solver is not None and solver.nodes:
            mp_centers = np.array([node.center for node in solver.nodes])
            fig.add_trace(
                go.Scatter3d(
                    x=mp_centers[:, 0],
                    y=mp_centers[:, 1],
                    z=mp_centers[:, 2],
                    mode="markers",
                    name="Multipole Nodes",
                    marker=dict(size=4, color="black", symbol="x"),
                )
            )

        fig.add_trace(
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="markers",
                name="System Barycenter",
                marker=dict(size=6, color="crimson", symbol="diamond"),
            )
        )

        fig.update_layout(
            title=title,
            height=540,
            width=720,
            margin=dict(l=0, r=0, t=40, b=0),
            uirevision="keep_camera",
            scene=dict(
                xaxis=dict(title="X (km)", range=[-65000, 65000]),
                yaxis=dict(title="Y (km)", range=[-65000, 65000]),
                zaxis=dict(title="Z (km)", range=[-15000, 15000]),
                aspectmode="manual",
                aspectratio=dict(x=1, y=1, z=0.45),
            ),
            legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.75)"),
        )
        return fig

    def _step_and_render_orbit(
        self, frame: int, dt_hours: float
    ) -> pn.Row:
        """Advance orbital simulation one step and render live telemetry.

        Parameters
        ----------
        frame : int
            Current playback frame index.
        dt_hours : float
            Time step per frame in hours.

        Returns
        -------
        pn.Row
            Panel row containing the 3D Plotly viewport and telemetry text.
        """
        if frame > 0:
            self.simulator.step(dt_hours=dt_hours, substeps=10)

        bodies = self.simulator.bodies
        ensemble = bodies[0] + bodies[1]
        for b in bodies[2:]:
            ensemble = ensemble + b

        solver = MultipoleGravitySolver(ensemble, n_clusters=18)
        phi_probe = solver.evaluate_multipole(
            self.probe_point, order=self.order_selector.value
        )

        fig_3d = self._build_plotly_3d_system(
            bodies=bodies,
            ensemble=ensemble,
            trails=self.simulator.trails,
            title=(
                f"Interactive 3D Orbit Simulation | "
                f"Elapsed: {self.simulator.elapsed_days:.2f} Days"
            ),
        )

        status = pn.pane.Markdown(
            f"### Live Simulation Telemetry\n"
            f"- **Simulated Time:** `{self.simulator.elapsed_days:.2f} "
            f"Earth days` (`{self.simulator.elapsed_days / 6.387:.2f}` "
            f"Pluto-Charon orbits)\n"
            f"- **Active Point Masses:** `{len(ensemble):,}`\n"
            f"- **Live KDTree Rebuild:** "
            f"`{solver.kdtree_build_time * 1000:.2f} ms`\n"
            f"- **Live Probe Potential (Order {self.order_selector.value}):** "
            f"`{phi_probe:.6e} km²/s²`\n\n"
            f"*Tip: Drag with your mouse to rotate in 3D or scroll to zoom "
            f"while playing.*"
        )
        return pn.Row(pn.pane.Plotly(fig_3d), status)

    def _run_and_render(
            self,
            std_ratio: float,
            mass_mult: float,
            n_points: int,
            mp_order: int,
    ) -> pn.Row:
        """Compute multipole potentials and render 3D view plus error chart.

        Parameters
        ----------
        std_ratio : float
            Interior density spread relative to radius.
        mass_mult : float
            System mass scaling multiplier.
        n_points : int
            Total target point-mass count.
        mp_order : int
            Selected multipole expansion order (0, 1, or 2).

        Returns
        -------
        pn.Row
            Panel row with 3D Plotly scatter plot, error bar chart, and stats.
        """
        t0 = time.perf_counter()

        bodies = create_pluto_system(
            total_n=n_points,
            std_ratio=std_ratio,
            mass_multiplier=mass_mult,
        )
        ensemble = bodies[0] + bodies[1]
        for b in bodies[2:]:
            ensemble = ensemble + b

        solver = MultipoleGravitySolver(ensemble, n_clusters=24)
        solver.build_multipole_tree()

        t_exact0 = time.perf_counter()
        phi_exact = solver.evaluate_direct_exact(self.probe_point)
        t_exact = time.perf_counter() - t_exact0

        errors_pct: dict[int, float] = {}
        t_mp_selected = 0.0
        phi_selected = 0.0
        for order in (0, 1, 2):
            t_mp0 = time.perf_counter()
            phi_approx = solver.evaluate_multipole(
                self.probe_point, order=order
            )
            dt = time.perf_counter() - t_mp0
            errors_pct[order] = (
                abs((phi_approx - phi_exact) / phi_exact) * 100.0
            )
            if order == mp_order:
                t_mp_selected = dt
                phi_selected = phi_approx

        nn_dists, _ = solver.query_kdtree_neighbors(self.probe_point, k=10)
        total_elapsed = time.perf_counter() - t0
        data_mb = (
            ensemble.coordinates.nbytes + ensemble.masses.nbytes
        ) / (1024 ** 2)

        fig_3d = self._build_plotly_3d_system(
            bodies=bodies,
            ensemble=ensemble,
            solver=solver,
            title="Interactive 3D Point-Mass Cloud & Multipole Nodes",
        )
        fig_err = self._build_error_chart(errors_pct, mp_order)

        telemetry = (
            f"### Numerical Accuracy & Optimization Telemetry\n"
            f"- **Active Point Masses (`len(ensemble)`):** "
            f"`{len(ensemble):,}`\n"
            f"- **Exact Potential ($\\Phi_{{exact}}$):** "
            f"`{phi_exact:.6e} km²/s²`\n"
            f"- **Multipole Order {mp_order} ($\\Phi_{{mp}}$):** "
            f"`{phi_selected:.6e} km²/s²`\n"
            f"- **Relative Approximation Error:** "
            f"`{errors_pct[mp_order]:.4f}%`\n"
            f"- **KDTree Build Time:** "
            f"`{solver.kdtree_build_time * 1000:.2f} ms`\n"
            f"- **Multipole Eval vs Direct Eval:** "
            f"`{t_mp_selected * 1000:.3f} ms` vs "
            f"`{t_exact * 1000:.3f} ms`\n"
            f"- **Nearest Point Mass to Probe:** `{nn_dists[0]:,.1f} km`\n"
            f"- **Array Memory Footprint:** `{data_mb:.2f} MB` "
            f"(Total step: `{total_elapsed:.3f} s`)"
        )
        return pn.Row(
            pn.pane.Plotly(fig_3d),
            pn.Column(
                pn.pane.Matplotlib(fig_err, tight=True, dpi=105),
                pn.pane.Markdown(telemetry, width=420),
            ),
        )

    # marginal error check
    def _build_error_chart(
            self, errors_pct: dict[int, float], active_order: int
    ) -> Figure:
        """Build Matplotlib bar chart comparing multipole expansion errors.

        Parameters
        ----------
        errors_pct : dict of int to float
            Relative percentage errors keyed by multipole order (0, 1, 2).
        active_order : int
            Currently highlighted multipole order.

        Returns
        -------
        matplotlib.figure.Figure
            Generated Matplotlib figure object.
        """
        fig, ax = plt.subplots(figsize=(4.4, 2.8))
        orders = [
            "Order 0\n(Monopole)",
            "Order 1\n(+ Dipole)",
            "Order 2\n(+ Quadrupole)",
        ]
        vals = [errors_pct[0], errors_pct[1], errors_pct[2]]
        bar_colors = [
            "#8da0cb" if i != active_order else "#fc8d62" for i in range(3)
        ]
        bars = ax.bar(
            orders, vals, color=bar_colors, edgecolor="black", width=0.5
        )
        ax.set_title("Multipole Error vs. Direct O(N)", fontsize=10)
        ax.set_ylabel("Relative Error (%)", fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.6)

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.4f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        fig.tight_layout()
        plt.close(fig)
        return fig

    def _run_10m_tab(self, event: object = None) -> pn.Column:
        """Execute scaling benchmark and render summary table and plots.

        Parameters
        ----------
        event : object, optional
            Panel button click event payload, by default None.

        Returns
        -------
        pn.Column
            Panel column containing Markdown benchmark table and scaling plots.
        """
        rows = run_ten_million_scaling_benchmark()

        md_lines = [
            "### Stage 7: Scaling Benchmark Results "
            "(n = 10,000 → 10,000,000)\n",
            "| n Points | KDTree Build (s) | Multipole Solve (s) | "
            "Direct O(N) (s) | Order-2 Error (%) | Array RAM (MB) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md_lines.append(
                f"| {r['n']:,} | {r['kdtree_s']:.3f} | "
                f"{r['multipole_s']:.3f} | {r['direct_s']:.3f} | "
                f"{r['error_pct']:.5f}% | {r['ram_mb']:.1f} |"
            )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
        ns = [r["n"] for r in rows]
        ax1.plot(
            ns, [r["kdtree_s"] for r in rows], "o-", label="KDTree Build (s)"
        )
        ax1.plot(
            ns,
            [r["multipole_s"] for r in rows],
            "s-",
            label="Multipole Solve (s)",
        )
        ax1.plot(
            ns, [r["direct_s"] for r in rows], "^--", label="Direct O(N) (s)"
        )
        ax1.set_xscale("log")
        ax1.set_xlabel("Point-Mass Count (n)")
        ax1.set_ylabel("Time (seconds)")
        ax1.set_title("Runtime Scaling up to 10,000,000 Points")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend()

        ax2.plot(ns, [r["ram_mb"] for r in rows], "d-", color="#ff7f0e")
        ax2.set_xscale("log")
        ax2.set_xlabel("Point-Mass Count (n)")
        ax2.set_ylabel("Memory Footprint (MB)")
        ax2.set_title("Linear O(N) Memory Scaling")
        ax2.grid(True, linestyle=":", alpha=0.6)

        fig.tight_layout()
        plt.close(fig)

        return pn.Column(
            pn.pane.Markdown("\n".join(md_lines)),
            pn.pane.Matplotlib(fig, dpi=105),
        )

    # Panel

    def panel_app(self) -> pn.Column:
        """Assemble the complete multi-tab HoloViz Panel application.

        Returns
        -------
        pn.Column
            Root Panel layout containing controls and tabs.
        """
        title = pn.pane.Markdown(
            "# Pluto-Charon Barycentric System: "
            "KDTree, Multipole & 3D Orbital Simulation"
        )
        shared_controls = pn.Column(
            pn.Row(self.std_slider, self.mass_slider, self.n_slider),
            pn.Row(
                pn.pane.Markdown("**Expansion Order:**"), self.order_selector
            ),
        )
        sim_controls = pn.Row(
            self.sim_player, self.dt_slider, self.reset_btn
        )

        tabs = pn.Tabs(
            ("1. Multipole & Accuracy Explorer", self.static_view),
            (
                "2. Live 3D Orbital Simulation",
                pn.Column(sim_controls, self.sim_view),
            ),
            (
                "3. Stage 7: 10M Scaling Profiler",
                pn.Column(self.bench_btn, self.bench_view),
            ),
        )
        return pn.Column(title, shared_controls, tabs)


def main() -> None:
    """Run default Pluto-Charon multipole verification and save figures."""
    from pathlib import Path

    out_dir = Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    probe = np.array([8000.0, 12000.0, 3500.0], dtype=np.float64)
    bodies = create_pluto_system(
        total_n=15_000, std_ratio=0.45, mass_multiplier=1.0
    )
    ensemble = bodies[0] + bodies[1]
    for b in bodies[2:]:
        ensemble = ensemble + b

    solver = MultipoleGravitySolver(ensemble, n_clusters=24)
    solver.build_multipole_tree()
    phi_exact = solver.evaluate_direct_exact(probe)

    errors_pct: dict[int, float] = {}
    for order in (0, 1, 2):
        phi_approx = solver.evaluate_multipole(probe, order=order)
        errors_pct[order] = (
            abs((phi_approx - phi_exact) / phi_exact) * 100.0
        )

    # Multipole convergence vs. exact O(N)
    print("=== QUANTITATIVE VERIFICATION CHECKS ===", flush=True)
    print(f"Exact Potential Phi_exact : {phi_exact:.8e} km^2/s^2", flush=True)
    for order in (0, 1, 2):
        print(
            f"Order-{order} Relative Error  : {errors_pct[order]:.6f}%",
            flush=True,
        )

    # Pluto-Charon orbital period check
    sim = MultipoleOrbitalSimulator(bodies)
    r_init = float(
        np.linalg.norm(
            bodies[1].barycentric_pos - bodies[0].barycentric_pos
        )
    )
    # Pluto-Charon period (~6.387 days = 153.288 hours)
    sim.step(dt_hours=153.288, substeps=300)
    r_final = float(
        np.linalg.norm(
            bodies[1].barycentric_pos - bodies[0].barycentric_pos
        )
    )
    sep_drift_pct = abs((r_final - r_init) / r_init) * 100.0
    print(
        f"Pluto-Charon Separation Drift (1 Orbit): {sep_drift_pct:.4f}%",
        flush=True,
    )

    # Save required
    dashboard = PlutoMultipoleDashboard()
    fig_err = dashboard._build_error_chart(errors_pct, active_order=2)
    fig_err.savefig(
        out_dir / "multipole_error.png", dpi=150, bbox_inches="tight"
    )

    fig_orbit, ax_orbit = plt.subplots(figsize=(6.0, 6.0))
    for body in bodies:
        tr = np.array(sim.trails[body.name])
        ax_orbit.scatter(
            body.barycentric_pos[0],
            body.barycentric_pos[1],
            label=body.name,
            color=dashboard.PALETTE[body.name],
            s=40,
        )
        if len(tr) > 1:
            ax_orbit.plot(
                tr[:, 0], tr[:, 1], color=dashboard.PALETTE[body.name], lw=1.2
            )
    ax_orbit.set_xlabel("X (km)")
    ax_orbit.set_ylabel("Y (km)")
    ax_orbit.set_title("Pluto System Barycentric Positions (1 Orbit)")
    ax_orbit.axis("equal")
    ax_orbit.grid(True, linestyle=":", alpha=0.6)
    ax_orbit.legend()
    fig_orbit.tight_layout()
    fig_orbit.savefig(
        out_dir / "pluto_orbits.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig_orbit)


# Entry
if __name__ == "__main__":
    if "--benchmark-10m" in sys.argv:
        run_ten_million_scaling_benchmark()
    else:
        main()
elif __name__.startswith("bokeh"):
    dashboard = PlutoMultipoleDashboard().panel_app()
    dashboard.servable()
