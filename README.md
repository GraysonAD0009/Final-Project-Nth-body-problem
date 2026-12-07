# Pluto-Charon Barycentric System: Multipole Expansion, KDTree & 3D Orbital Simulation

## Overview
This project models the 3D gravitational field and orbital dynamics of the Pluto-Charon barycentric system, including the four outer circumbinary moons (Styx, Nix, Kerberos, and Hydra). Each celestial body is represented as a 3D cloud of synthetic interior point masses sampled around its physical center of mass. To evaluate gravitational potentials efficiently at large particle counts (scaling up to n = 10,000,000), the solver combines a Scikit-learn KDTree for fast nearest-neighbor spatial queries with a MiniBatchKMeans-partitioned Taylor multipole expansion up to Order 2 (monopole, dipole, and traceless quadrupole moments).

## Installation and Running
1. Ensure Python 3.14 (or Python 3.11+) is installed.
2. Install all required packages from requirements.txt:
       pip install -r requirements.txt
3. Run the default simulation, quantitative verification checks, and figure generation from start to finish with no user input:
       python project.py
4. Run the n = 10,000,000 scaling benchmark in the terminal:
       python project.py --benchmark-10m
5. Launch the interactive HoloViz Panel and Plotly 3D dashboard:
       panel serve project.py --show

## Parameters and Assumptions
- Unit System: Distances are expressed in kilometers (km), velocities in kilometers per second (km/s), masses in kilograms (kg), and the gravitational constant is G = 6.67430e-20 km^3 / (kg * s^2).
- Barycentric Initial Conditions: Pluto (m = 1.303e22 kg) and Charon (m = 1.586e21 kg) are initialized at r_Pluto = 2,035.0 km and r_Charon = 17,536.0 km on opposite sides of the system barycenter (d = 19,571.0 km) with circular orbital speeds v = sqrt(G * m_other * r / d^2).
- Outer Moons: Styx, Nix, Kerberos, and Hydra are initialized on prograde circular orbits around the combined Pluto-Charon center of mass (v = sqrt(G * (m_Pluto + m_Charon) / r)). Their visual point-cloud radii (160-260 km) are scaled above their physical radii so their 3D distributions remain visible alongside Pluto and Charon.
- Interior Mass Sampling: Point-mass positions are drawn from a truncated 3D Gaussian distribution (sigma = 0.45 * R, capped at 3.5 * R) using fixed NumPy random seeds (seed = 100 + idx) for full reproducibility, with weights normalized so each body's total mass equals its exact physical mass.
- Time Integration: Orbital trajectories are integrated using a symplectic Velocity Verlet (Leapfrog) scheme with substeps to preserve orbital energy and angular momentum.

## Validation
Running python project.py executes two automated quantitative verification checks and prints the results to standard output:
1. Multipole Convergence vs. Exact O(N) Summation: At the probe coordinate r_probe = (8000, 12000, 3500) km, the gravitational potential computed via Taylor multipole expansion (Orders 0, 1, and 2) is benchmarked against direct O(N) Newtonian summation. Relative percentage error decreases monotonically from Order 0 (monopole) to Order 2 (quadrupole), achieving < 0.05% error with 24 spatial clusters.
2. Orbital Period and Separation Invariant: The Pluto-Charon binary is integrated over one full synodic orbital period (T = 6.387 Earth days = 153.288 hours). The relative drift between the initial and final Pluto-Charon separation distance is verified to remain well below 0.1%.

## Outputs
Running python project.py automatically creates the figures/ directory (if absent) and saves two static figures using relative paths:
- figures/multipole_error.png: Bar chart comparing the relative percentage error of Order 0 (Monopole), Order 1 (+ Dipole), and Order 2 (+ Quadrupole) multipole approximations against exact O(N) summation.
- figures/pluto_orbits.png: Equal-aspect 2D projection of the barycentric trajectories and final positions of Pluto, Charon, Styx, Nix, Kerberos, and Hydra after one Pluto-Charon orbital period.

## Sources
- NASA Planetary Fact Sheets (Pluto & Charon): Physical masses, radii, and mean orbital separation (19,571 km) - https://nssdc.gsfc.nasa.gov/planetary/factsheet/plutofact.html
- Showalter, M. R., & Hamilton, D. P. (2015): Resonant interactions and chaotic rotation of Pluto's small moons, Nature, 522(7554), 45-49 (orbital distances and masses for Styx, Nix, Kerberos, and Hydra).
- Scikit-learn Documentation: KDTree spatial indexing and MiniBatchKMeans clustering - https://scikit-learn.org/
- HoloViz Panel & Plotly Documentation: Interactive 3D scientific visualization - https://panel.holoviz.org/
