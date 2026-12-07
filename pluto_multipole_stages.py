import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.neighbors import KDTree
from sklearn.cluster import MiniBatchKMeans
import panel as pn

pn.extension("plotly")

# Naming conventions may be difficult to keep track up
# Will readjust as needed

# Gravitational Constant, km^3 / (kg * s^2)
G_KM = 6.67430e-20

# Object oriented foundation
class CelestialBody(ABC):
    """Abstract Base Class enforcing the contract for 3D gravitating bodies."""

    def __init__(self, name: str, barycentric_pos_km: tuple, mass_kg: float, radius_km: float):
        self.name = name
        self.barycentric_pos = np.array(barycentric_pos_km, dtype=np.float64)
        self.base_mass = float(mass_kg)
        self.radius = float(radius_km)
        self.coordinates = np.empty((0, 3), dtype=np.float64)
        self.masses = np.empty(0, dtype=np.float64)

    @abstractmethod
    def sample_interior_masses(
        self, n_points: int, std_ratio: float, mass_multiplier: float, seed: int = 42
    ):
        """Generate synthetic 3D point masses around the body's physical barycentric position."""
        pass

    @abstractmethod
    def exact_potential_at(self, target_point: np.ndarray) -> float:
        """Compute exact O(N) Newtonian gravitational potential at a 3D coordinate."""
        pass

    # Dunder
    def __len__(self) -> int:
        return len(self.masses)

    def __repr__(self) -> str:
        total_m = np.sum(self.masses) if len(self) > 0 else self.base_mass
        return f"{self.__class__.__name__}('{self.name}', n={len(self):,}, mass={total_m:.3e} kg)"

    def __gt__(self, other: "CelestialBody") -> bool:
        """Compare bodies by total active mass."""
        m_self = np.sum(self.masses) if len(self) > 0 else self.base_mass
        m_other = np.sum(other.masses) if len(other) > 0 else other.base_mass
        return m_self > m_other

    def __add__(self, other: "CelestialBody") -> "BarycentricEnsemble":
        """Combine planetary bodies into a unified barycentric ensemble via `+`."""
        return BarycentricEnsemble.combine(self, other)


class BarycentricEnsemble:
    """Container holding combined 3D coordinates, masses, and body labels."""

    def __init__(self, coordinates: np.ndarray, masses: np.ndarray, labels: np.ndarray):
        self.coordinates = coordinates
        self.masses = masses
        self.labels = labels

    @classmethod
    def combine(cls, left, right) -> "BarycentricEnsemble":
        c1, m1 = left.coordinates, left.masses
        l1 = left.labels if isinstance(left, BarycentricEnsemble) else np.full(len(left), left.name)

        c2, m2 = right.coordinates, right.masses
        l2 = right.labels if isinstance(right, BarycentricEnsemble) else np.full(len(right), right.name)

        return cls(
            coordinates=np.vstack([c1, c2]),
            masses=np.concatenate([m1, m2]),
            labels=np.concatenate([l1, l2]),
        )

    def __add__(self, other) -> "BarycentricEnsemble":
        return BarycentricEnsemble.combine(self, other)

    def __len__(self) -> int:
        return len(self.masses)

# Point Mass Gnerator
class PlanetaryBody(CelestialBody):
    """
    Concrete planetary body separating physical orbital position/velocity (km, km/s)
    from synthetic Gaussian interior density spread (std_ratio * radius_km).
    """

    def __init__(
        self,
        name: str,
        barycentric_pos_km: tuple,
        velocity_kms: tuple,
        mass_kg: float,
        radius_km: float,
    ):
        super().__init__(name, barycentric_pos_km, mass_kg, radius_km)
        self.velocity = np.array(velocity_kms, dtype=np.float64)
        self.acceleration = np.zeros(3, dtype=np.float64)

    def sample_interior_masses(
        self, n_points: int, std_ratio: float = 0.45, mass_multiplier: float = 1.0, seed: int = 42
    ):
        rng = np.random.default_rng(seed)
        sigma_km = self.radius * std_ratio

        offsets = rng.normal(loc=0.0, scale=sigma_km, size=(n_points, 3))
        norms = np.linalg.norm(offsets, axis=1, keepdims=True)
        max_r = 3.5 * self.radius
        scale_back = np.where(norms > max_r, max_r / np.maximum(norms, 1e-9), 1.0)
        self.coordinates = self.barycentric_pos + (offsets * scale_back)

        r_norm = np.linalg.norm(offsets * scale_back, axis=1) / max(self.radius, 1.0)
        raw_weights = np.exp(-0.5 * r_norm) * rng.uniform(0.9, 1.1, size=n_points)
        total_mass = self.base_mass * mass_multiplier
        self.masses = (raw_weights / np.sum(raw_weights)) * total_mass

    def translate(self, delta_pos_km: np.ndarray):
        """Moves the body center and all its generated point masses by delta_pos_km."""
        self.barycentric_pos = self.barycentric_pos + delta_pos_km
        if len(self.coordinates) > 0:
            self.coordinates = self.coordinates + delta_pos_km

    def exact_potential_at(self, target_point: np.ndarray) -> float:
        diffs = target_point - self.coordinates
        dists = np.maximum(np.linalg.norm(diffs, axis=1), 1.0)
        return float(-np.sum(G_KM * self.masses / dists))

# Scikit learn and KD-Tree
@dataclass
class MultipoleNode:
    """Stores multipole moments (Monopole, Dipole, Quadrupole) for a spatial cluster."""
    center: np.ndarray
    monopole: float
    dipole: np.ndarray
    quadrupole: np.ndarray

class MultipoleGravitySolver:
    """
    Hybrid solver combining:
      1. Scikit-learn KDTree for fast O(N log N) near-field direct summation.
      2. Scikit-learn MiniBatchKMeans + Taylor Multipole Expansion (Orders 0, 1, 2)
         for far-field gravitational approximation.
    """

    def __init__(self, ensemble: BarycentricEnsemble, n_clusters: int = 24, leaf_size: int = 40):
        self.ensemble = ensemble
        self.n_clusters = min(n_clusters, max(1, len(ensemble) // 10))
        self.t_index_start = time.perf_counter()
        self.kdtree = KDTree(ensemble.coordinates, leaf_size=leaf_size, metric="euclidean")
        self.kdtree_build_time = time.perf_counter() - self.t_index_start
        self.nodes: list[MultipoleNode] = []

    def build_multipole_tree(self):
        """Partitions point masses into spatial cells and precomputes multipole tensors."""
        coords = self.ensemble.coordinates
        masses = self.ensemble.masses

        kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters, random_state=42, n_init="auto", batch_size=8192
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

            self.nodes.append(MultipoleNode(center=r0, monopole=M, dipole=P, quadrupole=Q))

    def evaluate_multipole(self, target_point: np.ndarray, order: int = 2) -> float:
        """Evaluates gravitational potential at target_point up to expansion `order` (0, 1, or 2)."""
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
        """Exact O(N) Newtonian potential across all n point masses for accuracy benchmarking."""
        diffs = target_point - self.ensemble.coordinates
        dists = np.maximum(np.linalg.norm(diffs, axis=1), 1.0)
        return float(-np.sum(G_KM * self.ensemble.masses / dists))

    def query_kdtree_neighbors(self, target_point: np.ndarray, k: int = 25):
        """Uses Scikit-learn KDTree to find k nearest point masses to target_point."""
        k_safe = min(k, len(self.ensemble))
        dists, indices = self.kdtree.query([target_point], k=k_safe)
        return dists[0], indices[0]

# 3D orbital body array
class MultipoleOrbitalSimulator:
    """
    Integrates 3D orbital motion of the Pluto system using Velocity Verlet (Leapfrog)
    and gravitational accelerations computed from the multipole center-of-mass nodes.
    """

    def __init__(self, bodies: list[PlanetaryBody]):
        self.bodies = bodies
        self.elapsed_days = 0.0
        self.trails = {b.name: [b.barycentric_pos.copy()] for b in bodies}
        self._compute_accelerations()

    def _compute_accelerations(self):
        """Computes net gravitational acceleration on each body using multipole centroids."""
        com_positions = []
        total_masses = []
        for b in self.bodies:
            m_tot = float(np.sum(b.masses))
            com = np.average(b.coordinates, axis=0, weights=b.masses)
            com_positions.append(com)
            total_masses.append(m_tot)

        com_positions = np.array(com_positions)
        total_masses = np.array(total_masses)

        for i, body in enumerate(self.bodies):
            acc = np.zeros(3, dtype=np.float64)
            for j in range(len(self.bodies)):
                if i == j:
                    continue
                r_vec = com_positions[j] - com_positions[i]
                dist = max(float(np.linalg.norm(r_vec)), 10.0)
                acc += G_KM * total_masses[j] * r_vec / (dist ** 3)
            body.acceleration = acc

    def step(self, dt_hours: float = 6.0, substeps: int = 12):
        """Advances the 3D system forward by `dt_hours` using Velocity Verlet substeps."""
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


def create_pluto_system(total_n: int, std_ratio: float, mass_multiplier: float) -> list[PlanetaryBody]:
    """
    Creates the Pluto barycentric system with realistic positions (km),
    circular barycentric orbital velocities (km/s), and masses (kg).
    """
    # Mass
    m_pluto = 1.303e22 * mass_multiplier
    m_charon = 1.586e21 * mass_multiplier
    m_sys = m_pluto + m_charon

    # Radius (distance from barycenter), Orbital Velocities 
    r_pluto = 2035.0
    r_charon = 17536.0
    v_pluto = np.sqrt(G_KM * m_charon * r_pluto / (19571.0 ** 2))
    v_charon = np.sqrt(G_KM * m_pluto * r_charon / (19571.0 ** 2))

    def circ_vel(x, y):
        r = np.hypot(x, y)
        v_mag = np.sqrt(G_KM * m_sys / r)
        return (-v_mag * (y / r), v_mag * (x / r), 0.0)

    specs = [
        ("Pluto",    (-r_pluto,   0.0,     0.0), (0.0, -v_pluto,  0.0), 1.303e22, 1188.3),
        ("Charon",   (r_charon,   0.0,     0.0), (0.0,  v_charon, 0.0), 1.586e21,  606.0),
        ("Styx",     (31000.0,  29500.0,   420.0), circ_vel(31000.0,  29500.0), 7.500e15, 160.0),
        ("Nix",      (-24000.0, 42300.0,  -650.0), circ_vel(-24000.0, 42300.0), 4.500e16, 230.0),
        ("Kerberos", (-51000.0, -26500.0,  890.0), circ_vel(-51000.0, -26500.0), 1.650e16, 190.0),
        ("Hydra",    (45500.0, -46200.0, -1100.0), circ_vel(45500.0, -46200.0), 4.800e16, 260.0),
    ]

    weights = np.array([0.45, 0.27, 0.06, 0.08, 0.06, 0.08])
    counts = np.maximum(50, (weights * total_n).astype(int))

    bodies = []
    for idx, (name, pos, vel, mass, rad) in enumerate(specs):
        body = PlanetaryBody(
            name=name, barycentric_pos_km=pos, velocity_kms=vel, mass_kg=mass, radius_km=rad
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
def run_ten_million_scaling_benchmark() -> list[dict]:
    """
    Fast profiler measuring KDTree indexing, multipole solve time, relative error,
    and array memory footprint from n = 10,000 up to n = 10,000,000.
    """
    probe = np.array([8000.0, 12000.0, 3500.0], dtype=np.float64)
    step_counts = [10_000, 100_000, 1_000_000, 5_000_000, 10_000_000]
    results = []

    print("\n=== Benchmark Approaching n = 10,000,000 ===", flush=True)
    print(
        f"{'n Points':>12} | {'KDTree (s)':>10} | {'Multipole (s)':>13} | "
        f"{'Direct (s)':>10} | {'Order-2 Err':>11} | {'Data RAM (MB)':>13}",
        flush=True,
    )
    print("-" * 82, flush=True)

    for n in step_counts:
        bodies = create_pluto_system(total_n=n, std_ratio=0.45, mass_multiplier=1.0)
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
        data_mb = (ensemble.coordinates.nbytes + ensemble.masses.nbytes) / (1024 ** 2)

        row = {
            "n": len(ensemble),
            "kdtree_s": solver.kdtree_build_time,
            "multipole_s": t_mp,
            "direct_s": t_dir,
            "error_pct": rel_err,
            "ram_mb": data_mb,
        }
        results.append(row)
        print(
            f"{row['n']:>12,} | {row['kdtree_s']:>10.3f} | {row['multipole_s']:>13.3f} | "
            f"{row['direct_s']:>10.3f} | {row['error_pct']:>10.5f}% | {row['ram_mb']:>13.1f}",
            flush=True,
        )
    return results

# Plotly system
class PlutoMultipoleDashboard:
    """Interactive HoloViz Panel UI with Plotly 3D Viewports + 10M Scaling Profiler."""

    # Colors can be adjusted for me
    PALETTE = {
        "Pluto": "#d95f02",
        "Charon": "#7570b3",
        "Styx": "#66a61e",
        "Nix": "#1b9e77",
        "Kerberos": "#e6ab02",
        "Hydra": "#e7298a",
    }

    def __init__(self):
        self.probe_point = np.array([8000.0, 12000.0, 3500.0], dtype=np.float64)

        # Shared System Controls
        self.std_slider = pn.widgets.FloatSlider(
            name="Interior Spread (Std Dev / Radius)", start=0.15, end=1.50, step=0.05, value=0.45
        )
        self.mass_slider = pn.widgets.FloatSlider(
            name="System Mass Multiplier", start=0.2, end=5.0, step=0.2, value=1.0
        )
        self.n_slider = pn.widgets.IntSlider(
            name="Point-Mass Count (n)", start=2_000, end=100_000, step=2_000, value=15_000
        )
        self.order_selector = pn.widgets.RadioButtonGroup(
            name="Multipole Expansion Order",
            options={"Order 0 (Monopole)": 0, "Order 1 (Dipole)": 1, "Order 2 (Quadrupole)": 2},
            value=2,
            button_type="primary",
        )

        # 3D Simulation Controls
        self.sim_player = pn.widgets.Player(
            name="Orbital Playback", start=0, end=500, value=0, step=1, interval=300, loop_policy="loop"
        )
        self.dt_slider = pn.widgets.FloatSlider(
            name="Time Step per Frame (Hours)", start=1.0, end=24.0, step=1.0, value=6.0
        )
        self.reset_btn = pn.widgets.Button(name="Reset Orbits", button_type="warning", width=120)
        self.reset_btn.on_click(self._reset_simulation)

        # SBenchmark Trigger
        self.bench_btn = pn.widgets.Button(
            name="Run 10,000,000-Point Scaling Benchmark", button_type="success", width=280
        )

        self.simulator = None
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

    def _reset_simulation(self, event=None):
        bodies = create_pluto_system(
            total_n=self.n_slider.value,
            std_ratio=self.std_slider.value,
            mass_multiplier=self.mass_slider.value,
        )
        self.simulator = MultipoleOrbitalSimulator(bodies)
        self.sim_player.value = 0

    def _build_plotly_3d_system(
        self, bodies, ensemble, solver=None, trails=None, title="3D Pluto Barycentric System"
    ) -> go.Figure:
        """Creates an interactive mouse-rotatable Plotly 3D scatter figure."""
        fig = go.Figure()

        n_total = len(ensemble)
        idx = np.random.choice(n_total, size=min(5500, n_total), replace=False)
        coords_sub = ensemble.coordinates[idx]
        labels_sub = ensemble.labels[idx]

        for body in bodies:
            color = self.PALETTE.get(body.name, "#333333")
            mask = labels_sub == body.name
            if np.any(mask):
                fig.add_trace(go.Scatter3d(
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

    def _step_and_render_orbit(self, frame: int, dt_hours: float):
        if frame > 0:
            self.simulator.step(dt_hours=dt_hours, substeps=10)

        bodies = self.simulator.bodies
        ensemble = bodies[0] + bodies[1]
        for b in bodies[2:]:
            ensemble = ensemble + b

        solver = MultipoleGravitySolver(ensemble, n_clusters=18)
        phi_probe = solver.evaluate_multipole(self.probe_point, order=self.order_selector.value)

        fig_3d = self._build_plotly_3d_system(
            bodies=bodies,
            ensemble=ensemble,
            trails=self.simulator.trails,
            title=f"Interactive 3D Orbit Simulation | Elapsed: {self.simulator.elapsed_days:.2f} Days",
        )

        status = pn.pane.Markdown(
            f"### Live Simulation Telemetry\n"
            f"- **Simulated Time:** `{self.simulator.elapsed_days:.2f} Earth days` "
            f"(`{self.simulator.elapsed_days / 6.387:.2f}` Pluto-Charon orbits)\n"
            f"- **Active Point Masses:** `{len(ensemble):,}`\n"
            f"- **Live KDTree Rebuild:** `{solver.kdtree_build_time * 1000:.2f} ms`\n"
            f"- **Live Probe Potential (Order {self.order_selector.value}):** `{phi_probe:.6e} km²/s²`\n\n"
            f"*Tip: Drag with your mouse to rotate in 3D or scroll to zoom while playing.*"
        )
        return pn.Row(pn.pane.Plotly(fig_3d), status)

    def _run_and_render(self, std_ratio: float, mass_mult: float, n_points: int, mp_order: int):
        t0 = time.perf_counter()

        bodies = create_pluto_system(total_n=n_points, std_ratio=std_ratio, mass_multiplier=mass_mult)
        ensemble = bodies[0] + bodies[1]
        for b in bodies[2:]:
            ensemble = ensemble + b

        solver = MultipoleGravitySolver(ensemble, n_clusters=24)
        solver.build_multipole_tree()

        t_exact0 = time.perf_counter()
        phi_exact = solver.evaluate_direct_exact(self.probe_point)
        t_exact = time.perf_counter() - t_exact0

        errors_pct = {}
        t_mp_selected = 0.0
        phi_selected = 0.0
        for order in (0, 1, 2):
            t_mp0 = time.perf_counter()
            phi_approx = solver.evaluate_multipole(self.probe_point, order=order)
            dt = time.perf_counter() - t_mp0
            errors_pct[order] = abs((phi_approx - phi_exact) / phi_exact) * 100.0
            if order == mp_order:
                t_mp_selected = dt
                phi_selected = phi_approx

        nn_dists, _ = solver.query_kdtree_neighbors(self.probe_point, k=10)
        total_elapsed = time.perf_counter() - t0
        data_mb = (ensemble.coordinates.nbytes + ensemble.masses.nbytes) / (1024 ** 2)

        fig_3d = self._build_plotly_3d_system(
            bodies=bodies,
            ensemble=ensemble,
            solver=solver,
            title="3D Point-Masses & Multipole Nodes",
        )
        fig_err = self._build_error_chart(errors_pct, mp_order)

        # Timers and Evals
        telemetry = (
            f"### Numerical Accuracy & Optimization Telemetry\n"
            f"- **Active Point Masses (`len(ensemble)`):** `{len(ensemble):,}`\n"
            f"- **Exact Potential ($\\Phi_{{exact}}$):** `{phi_exact:.6e} km²/s²`\n"
            f"- **Multipole Order {mp_order} ($\\Phi_{{mp}}$):** `{phi_selected:.6e} km²/s²`\n"
            f"- **Relative Approximation Error:** `{errors_pct[mp_order]:.4f}%`\n"
            f"- **KDTree Build Time:** `{solver.kdtree_build_time * 1000:.2f} ms`\n"
            f"- **Multipole Eval vs Direct Eval:** `{t_mp_selected * 1000:.3f} ms` vs `{t_exact * 1000:.3f} ms`\n"
            f"- **Nearest Point Mass to Probe:** `{nn_dists[0]:,.1f} km`\n"
            f"- **Array Memory Footprint:** `{data_mb:.2f} MB` (Total step: `{total_elapsed:.3f} s`)"
        )
        return pn.Row(
            pn.pane.Plotly(fig_3d),
            pn.Column(pn.pane.Matplotlib(fig_err, tight=True, dpi=105), pn.pane.Markdown(telemetry, width=420)),
        )

    # Marginal error check
    def _build_error_chart(self, errors_pct, active_order):
        fig, ax = plt.subplots(figsize=(4.4, 2.8))
        orders = ["Order 0\n(Monopole)", "Order 1\n(+ Dipole)", "Order 2\n(+ Quadrupole)"]
        vals = [errors_pct[0], errors_pct[1], errors_pct[2]]
        bar_colors = ["#8da0cb" if i != active_order else "#fc8d62" for i in range(3)]
        bars = ax.bar(orders, vals, color=bar_colors, edgecolor="black", width=0.5)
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
        plt.tight_layout()
        plt.close(fig)
        return fig

    def _run_10m_tab(self, event=None):
        rows = run_ten_million_scaling_benchmark()

        md_lines = [
            "### Stage 7: Scaling Benchmark Results (n = 10,000 → 10,000,000)\n",
            "| n Points | KDTree Build (s) | Multipole Solve (s) | Direct O(N) (s) | Order-2 Error (%) | Array RAM (MB) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md_lines.append(
                f"| {r['n']:,} | {r['kdtree_s']:.3f} | {r['multipole_s']:.3f} | "
                f"{r['direct_s']:.3f} | {r['error_pct']:.5f}% | {r['ram_mb']:.1f} |"
            )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
        ns = [r["n"] for r in rows]
        ax1.plot(ns, [r["kdtree_s"] for r in rows], "o-", label="KDTree Build (s)")
        ax1.plot(ns, [r["multipole_s"] for r in rows], "s-", label="Multipole Solve (s)")
        ax1.plot(ns, [r["direct_s"] for r in rows], "^--", label="Direct O(N) (s)")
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

        plt.tight_layout()
        plt.close(fig)

        return pn.Column(pn.pane.Markdown("\n".join(md_lines)), pn.pane.Matplotlib(fig, dpi=105))

    # Panel
    def panel_app(self):
        title = pn.pane.Markdown(
            "# Pluto-Charon Barycentric System: KDTree, Multipole & 3D Orbital Simulation"
        )
        shared_controls = pn.Column(
            pn.Row(self.std_slider, self.mass_slider, self.n_slider),
            pn.Row(pn.pane.Markdown("**Expansion Order:**"), self.order_selector),
        )
        sim_controls = pn.Row(self.sim_player, self.dt_slider, self.reset_btn)

        tabs = pn.Tabs(
            ("1. Multipole & Accuracy Explorer", self.static_view),
            ("2. Live 3D Orbital Simulation", pn.Column(sim_controls, self.sim_view)),
            ("3. Stage 7: 10M Scaling Profiler", pn.Column(self.bench_btn, self.bench_view)),
        )
        return pn.Column(title, shared_controls, tabs)

# terminal
if __name__ == "__main__" and "--benchmark-10m" in sys.argv:
    run_ten_million_scaling_benchmark()
else:
    dashboard = PlutoMultipoleDashboard().panel_app()
    dashboard.servable()
