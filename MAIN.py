import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import roots_jacobi
from scipy.integrate import quad, IntegrationWarning
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore", category=IntegrationWarning)


# ==========================================
# SOLVER
# ==========================================
class Solver:
    def __init__(self, slit_heights, period_width):
        self.target_heights = np.array(slit_heights)
        self.num_slits = len(slit_heights)
        self.period_width = period_width
        self.target_spacings = np.full(self.num_slits, period_width / self.num_slits)
        self.alphas = np.tile([0.5, 2.0, 0.5], self.num_slits)

    def get_prevertices(self, params):
        params = np.abs(params)
        intervals = []
        for i in range(self.num_slits):
            intervals.extend([params[2*i], params[2*i], params[2*i+1]]) 

        total_interval = np.sum(intervals)
        if total_interval < 1e-15: total_interval = 1.0 

        scale = np.pi / total_interval
        norm_intervals = np.array(intervals) * scale
        points = np.cumsum(norm_intervals)
        return np.concatenate(([0], points[:-1]))

    def smooth_derivative(self, z_nodes, prevertices, p1, p2, idx1, idx2):
        z = np.atleast_1d(z_nodes)
        log_val = np.zeros_like(z, dtype=float)

        for i, theta in enumerate(prevertices):
            exponent = self.alphas[i] - 1.0
            sin_dist = np.abs(np.sin(z - theta))

            if i == idx1:
                linear_dist = np.abs(z - p1)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = sin_dist / linear_dist
                    val = np.where(linear_dist < 1e-12, 1.0, ratio)
                log_val += exponent * np.log(val)
            elif i == idx2:
                linear_dist = np.abs(p2 - z)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = sin_dist / linear_dist
                    val = np.where(linear_dist < 1e-12, 1.0, ratio)
                log_val += exponent * np.log(val)
            else:
                log_val += exponent * np.log(np.maximum(sin_dist, 1e-20))

        return np.exp(log_val)

    def gauss_jacobi_integrate(self, p1, p2, idx1, idx2, prevertices):
        beta_p = (self.alphas[idx1] - 1.0) if idx1 is not None else 0.0
        alpha_p = (self.alphas[idx2] - 1.0) if idx2 is not None else 0.0

        x, w = roots_jacobi(10, alpha_p, beta_p)
        slope = (p2 - p1) / 2.0
        intercept = (p1 + p2) / 2.0
        z_nodes = slope * x + intercept

        smooth_vals = self.smooth_derivative(z_nodes, prevertices, p1, p2, idx1, idx2)
        scale = np.power(slope, alpha_p + beta_p + 1.0)
        return scale * np.sum(w * smooth_vals)

    def compute_geometry(self, prevertices):
        calc_h, calc_s = [], []

        for i in range(self.num_slits):
            idx_base, idx_tip, idx_base2 = 3*i, 3*i + 1, 3*i + 2

            h = self.gauss_jacobi_integrate(
                prevertices[idx_base], prevertices[idx_tip],
                idx_base, idx_tip, prevertices)
            calc_h.append(h)

            if i < self.num_slits - 1:
                s = self.gauss_jacobi_integrate(
                    prevertices[idx_base2], prevertices[idx_base2 + 1],
                    idx_base2, idx_base2 + 1, prevertices)
            else:
                s = self.gauss_jacobi_integrate(
                    prevertices[idx_base2], prevertices[0] + np.pi,
                    idx_base2, 0, prevertices)
            calc_s.append(s)

        return np.array(calc_h), np.array(calc_s)

    def solve(self):
        initial_guess = np.full(2 * self.num_slits, np.pi / (2 * self.num_slits))

        def objective(params):
            curr_prev = self.get_prevertices(params)
            h_raw, s_raw = self.compute_geometry(curr_prev)

            total_s = np.sum(s_raw)
            if total_s < 1e-12: total_s = 1.0
            C = self.period_width / total_s

            return np.concatenate(((h_raw * C) - self.target_heights, 
                                   (s_raw * C) - self.target_spacings))

        res = least_squares(objective, initial_guess, bounds=(0, np.inf),
                            ftol=1e-10, xtol=1e-10, max_nfev=2000, verbose=0)

        final_prev = self.get_prevertices(res.x)
        return final_prev


# ==========================================
# PLOTTER
# ==========================================
class Plotter:
    def __init__(self, slit_heights, period_width):
        self.period_width = float(period_width)
        self.slit_heights = np.array(slit_heights)
        self.num_slits = len(slit_heights)
        self.target_spacing = self.period_width / self.num_slits

        print(f"Solving Parameters (Target: {slit_heights}) ---")
        self.solver = Solver(slit_heights, period_width)
        self.prevertices = self.solver.solve()
        self.alphas = self.solver.alphas
        self.pole_powers = np.array(self.alphas) - 1.0

        self.C = self.period_width / np.pi

        self.z_anchor = self.prevertices[1]
        self.w_anchor = complex(0, self.slit_heights[0])

    def sc_derivative(self, z):
        log_val = 0j
        for theta, power in zip(self.prevertices, self.pole_powers):
            u = 1.0 - np.exp(2j * (z - theta))
            if abs(u) < 1e-14:
                u = 1e-14 + 1e-14j
            log_val += power * np.log(u)
        return self.C * np.exp(log_val)

    def _quad_leg(self, start, end):
        d = end - start

        def integrand_real(u):
            theta = (np.pi / 2.0) * u
            t = np.sin(theta)**2
            dt_du = np.pi * np.sin(theta) * np.cos(theta)
            return (self.sc_derivative(start + t * d) * d * dt_du).real

        def integrand_imag(u):
            theta = (np.pi / 2.0) * u
            t = np.sin(theta)**2
            dt_du = np.pi * np.sin(theta) * np.cos(theta)
            return (self.sc_derivative(start + t * d) * d * dt_du).imag

        r, _ = quad(integrand_real, 0, 1, limit=200)
        i, _ = quad(integrand_imag, 0, 1, limit=200)
        return complex(r, i)

    def map_point(self, z):
        return self.w_anchor + self._quad_leg(self.z_anchor, z)

    def plot(self, show_periods=5, show_streamlines=True):
        y_max = max(self.slit_heights) * 2
        print(f"--- Computing Conformal Grid ({show_periods} visible periods) ---")
        fig, ax = plt.subplots(figsize=(12, 6))

        slit_x_locations = [i * self.target_spacing for i in range(self.num_slits)]

        x_vals = np.linspace(0.0, np.pi, 160)
        y_vals = np.linspace(0.001, y_max, 80)

        half_k = show_periods // 2
        visible_start_k = -half_k
        visible_end_k = half_k + (1 if show_periods % 2 != 0 else 0)
        
        visible_range = range(visible_start_k, visible_end_k)
        padded_range = range(visible_start_k - 2, visible_end_k + 2)

        W_grid = np.zeros((len(y_vals), len(x_vals)), dtype=complex)
        
        print("    Integrating Canonical Grid...")
        for i, y in enumerate(tqdm(y_vals, desc="Mapping")):
            for j, x in enumerate(x_vals):
                W_grid[i, j] = self.map_point(complex(x, y))

        if show_streamlines:
            for i in range(len(y_vals)):
                pts = W_grid[i, :] 
                for k in padded_range:
                    ax.plot(pts.real + k * self.period_width, pts.imag, 'b-', linewidth=1.0, alpha=0.8)

        for j in range(len(x_vals) - 1):
            pts = W_grid[:, j] 
            for k in padded_range:
                ax.plot(pts.real + k * self.period_width, pts.imag, 'r--', linewidth=0.8, alpha=0.5)
        
        leftmost_slit_x = slit_x_locations[0] + visible_start_k * self.period_width
        rightmost_slit_x = slit_x_locations[-1] + (visible_end_k - 1) * self.period_width
        
        floor_min = leftmost_slit_x - self.target_spacing * 0.25
        floor_max = rightmost_slit_x + self.target_spacing * 0.25

        ax.plot([floor_min, floor_max], [0, 0], 'k-', linewidth=2.0)
        
        ax.annotate('', xy=(floor_min - 0.15, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=3.0, 
                                    mutation_scale=10, shrinkA=0, shrinkB=0, joinstyle='miter'))
        
        ax.annotate('', xy=(floor_max + 0.15, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=3.0, 
                                    mutation_scale=10, shrinkA=0, shrinkB=0, joinstyle='miter'))

        for k in visible_range:
            shift = k * self.period_width
            for i, h in enumerate(self.slit_heights):
                x_pos = slit_x_locations[i] + shift
                ax.plot([x_pos, x_pos], [0, h], 'k-', linewidth=3.0)

        ax.set_aspect('equal', adjustable='box')
        ax.set_ylim(-0.1, y_max)
        ax.set_xlim(floor_min - 0.2, floor_max + 0.2)
        plt.show()






test_geometries = [
    {
        "name": "1. Uniform Comb (3 Slits)",
        "heights": [1.0, 1.0, 1.0],
        "width": np.pi,
        "periods_to_show": 1
    },
    {
        "name": "2. Alternating Heights (4 Slits)",
        "heights": [1, 0.5, 1, 0.5],
        "width": np.pi,
        "periods_to_show": 2
    },
    {
        "name": "3. Central Spike (3 Slits)",
        "heights": [0.2, 2.0, 0.2],
        "width": np.pi,
        "periods_to_show": 3
    },
    # sinuisoidal
    {
        "name": "4. Sinusoidal Variation (5 Slits)",
        "heights": [1.0 + 0.5 * np.sin(i * np.pi / 2) for i in range(5)],
        "width": np.pi,
        "periods_to_show": 3
    },
    # exponential
    {
        "name": "5. Exponential Decay (4 Slits)",
        "heights": [2.0 * np.exp(-0.5 * i) for i in range(4)],
        "width": np.pi,
        "periods_to_show": 3
    },
]

for test in test_geometries:
    print("\n" + "="*60)
    print(f"Generating Plot: {test['name']}")
    print(f"Heights: {test['heights']} | Period Width: {test['width']:.4f}")
    print("="*60)

    try:
        mapper = Plotter(slit_heights=test['heights'], period_width=test['width'])
        mapper.plot(show_periods=test['periods_to_show'], show_streamlines=True)
    except Exception as e:
        print(f"Failed to generate plot for {test['name']}. Error: {e}")