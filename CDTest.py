import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import roots_jacobi
from scipy.integrate import quad, IntegrationWarning
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore", category=IntegrationWarning)


class Solver:
    def __init__(self, slit_heights, period_width):
        self.target_heights = np.array(slit_heights)
        self.num_slits = len(slit_heights)
        self.period_width = period_width
        self.target_spacings = np.full(self.num_slits, period_width / self.num_slits)
        self.alphas = np.tile([0.5, 2.0, 0.5], self.num_slits)

    def get_prevertices(self, params):
        params = np.abs(params)
        total_interval = np.sum(params)
        if total_interval < 1e-15: 
            total_interval = 1.0 

        scale = np.pi / total_interval
        norm_intervals = params * scale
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
        calc_h_left, calc_h_right, calc_s = [], [], []

        for i in range(self.num_slits):
            idx_base1, idx_tip, idx_base2 = 3*i, 3*i + 1, 3*i + 2

            h_L = self.gauss_jacobi_integrate(
                prevertices[idx_base1], prevertices[idx_tip],
                idx_base1, idx_tip, prevertices)
            calc_h_left.append(h_L)

            h_R = self.gauss_jacobi_integrate(
                prevertices[idx_tip], prevertices[idx_base2],
                idx_tip, idx_base2, prevertices)
            calc_h_right.append(h_R)

            if i < self.num_slits - 1:
                s = self.gauss_jacobi_integrate(
                    prevertices[idx_base2], prevertices[idx_base2 + 1],
                    idx_base2, idx_base2 + 1, prevertices)
            else:
                s = self.gauss_jacobi_integrate(
                    prevertices[idx_base2], prevertices[0] + np.pi,
                    idx_base2, 0, prevertices)
            calc_s.append(s)

        return np.array(calc_h_left), np.array(calc_h_right), np.array(calc_s)

    def solve(self):
        initial_guess = np.full(3 * self.num_slits, np.pi / (3 * self.num_slits))

        def objective(params):
            curr_prev = self.get_prevertices(params)
            h_left, h_right, s_raw = self.compute_geometry(curr_prev)

            total_s = np.sum(s_raw)
            if total_s < 1e-12: total_s = 1.0
            C = self.period_width / total_s

            return np.concatenate((
                (h_left * C) - self.target_heights,
                (h_right * C) - self.target_heights, 
                (s_raw * C) - self.target_spacings
            ))

        res = least_squares(objective, initial_guess, bounds=(0, np.inf),
                            ftol=1e-10, xtol=1e-10, max_nfev=4000, verbose=0)

        final_prev = self.get_prevertices(res.x)
        return final_prev


# ==========================================
# PLOTTER (Uniform Grid & Refined Arrows)
# ==========================================
class Plotter:
    def __init__(self, slit_heights, period_width):
        self.period_width = float(period_width)
        self.slit_heights = np.array(slit_heights)
        self.num_slits = len(slit_heights)
        self.target_spacing = self.period_width / self.num_slits

        print(f"\nSolving Parameters (Target: {slit_heights}) ---")
        self.solver = Solver(slit_heights, period_width)
        self.prevertices = self.solver.solve()
        self.alphas = self.solver.alphas
        self.pole_powers = np.array(self.alphas) - 1.0

        h_L_raw, h_R_raw, s_raw = self.solver.compute_geometry(self.prevertices)
        total_s = np.sum(s_raw)
        if total_s < 1e-12:
            total_s = 1.0

        self.C = self.period_width / total_s
        self.solved_heights = h_L_raw * self.C 
        self.solved_spacings = s_raw * self.C

        print(f"Solved heights: {np.round(self.solved_heights, 6).tolist()}")
        print(f"Target heights: {np.round(self.slit_heights, 6).tolist()}")

        self.z_anchor = self.prevertices[1]
        self.w_anchor = complex(0, self.slit_heights[0])
        self.path_height = max(3.0 * np.max(self.slit_heights), 1.0)
        self.z_ref_anchor = complex(self.z_anchor.real, self.path_height)
        self.anchor_to_ref = self._quad_leg(self.z_anchor, self.z_ref_anchor)

        self.tip_eval_eps = 1e-6
        self.tip_probe_offset = 0.01
        self.slit_tip_points, self.above_tip_points = self._compute_mapped_tip_probe_points()

    def sc_derivative(self, z):
        log_val = 0j
        for theta, power in zip(self.prevertices, self.pole_powers):
            u = 1.0 - np.exp(2j * (z - theta))
            if abs(u) < 1e-14:
                u = 1e-14 + 1e-14j
            log_val += power * np.log(u)
        return self.C * np.exp(log_val)

    def _sc_derivative_path(self, z_nodes):
        z = np.asarray(z_nodes, dtype=complex)
        log_val = np.zeros_like(z, dtype=complex)

        for theta, power in zip(self.prevertices, self.pole_powers):
            u = 1.0 - np.exp(2j * (z - theta))
            mag = np.maximum(np.abs(u), 1e-14)
            ang = np.unwrap(np.angle(u))
            log_u = np.log(mag) + 1j * ang
            log_val += power * log_u

        return self.C * np.exp(log_val)

    def _quad_leg(self, start, end):
        d = end - start
        u = np.linspace(0.0, 1.0, 121)
        theta = (np.pi / 2.0) * u
        t = np.sin(theta)**2
        dt_du = np.pi * np.sin(theta) * np.cos(theta)

        z_nodes = start + t * d
        deriv = self._sc_derivative_path(z_nodes)
        integrand = deriv * d * dt_du
        
        try:
            return np.trapezoid(integrand, u)
        except AttributeError:
            return np.trapz(integrand, u)

    def map_point(self, z):
        z = complex(z)
        x, y = z.real, z.imag

        if y <= 0:
            y = 1e-9

        z_ref_x = complex(x, self.path_height)
        z_end = complex(x, y)
        return (
            self.w_anchor
            + self.anchor_to_ref
            + self._quad_leg(self.z_ref_anchor, z_ref_x)
            + self._quad_leg(z_ref_x, z_end)
        )

    def _compute_mapped_tip_probe_points(self):
        tip_points = []
        above_points = []

        for i in range(self.num_slits):
            tip_prevertex = self.prevertices[3 * i + 1]
            w_tip = self.map_point(complex(tip_prevertex, self.tip_eval_eps))

            tip_points.append((w_tip.real, w_tip.imag))
            above_points.append((w_tip.real, w_tip.imag + self.tip_probe_offset))

        return np.array(tip_points), np.array(above_points)

    def plot(self, show_periods=5):
        y_max = max(self.slit_heights) * 2
        print(f"--- Computing Conformal Grid ({show_periods} visible periods) ---")
        fig, ax = plt.subplots(figsize=(12, 6))

        slit_x_locations = self.slit_tip_points[:, 0]

        x_vals = np.linspace(0.0, np.pi, 200)
        y_vals = np.linspace(0.05, y_max+1, 30)

        half_k = show_periods // 2
        visible_start_k = -half_k
        visible_end_k = half_k + (1 if show_periods % 2 != 0 else 0)
        
        visible_range = range(visible_start_k, visible_end_k)
        padded_range = range(visible_start_k - 1, visible_end_k + 1)

        W_grid = np.zeros((len(y_vals), len(x_vals)), dtype=complex)
        
        print("    Integrating Canonical Grid...")
        for i, y in enumerate(tqdm(y_vals, desc="Mapping")):
            for j, x in enumerate(x_vals):
                W_grid[i, j] = self.map_point(complex(x, y))

        for i in range(len(y_vals)):
            pts = W_grid[i, :] 
            for k in padded_range:
                ax.plot(pts.real + k * self.period_width, pts.imag, 'b-', linewidth=0.8, alpha=0.6)

        for j in range(len(x_vals) - 1):
            pts = W_grid[:, j] 
            for k in padded_range:
                ax.plot(pts.real + k * self.period_width, pts.imag, 'r--', linewidth=0.5, alpha=0.4)
        
        leftmost_slit_x = slit_x_locations[0] + visible_start_k * self.period_width
        rightmost_slit_x = slit_x_locations[-1] + (visible_end_k - 1) * self.period_width
        
        floor_min = leftmost_slit_x - self.target_spacing * 0.25
        floor_max = rightmost_slit_x + self.target_spacing * 0.25

        ax.plot([floor_min, floor_max], [0, 0], 'k-', linewidth=2.0)

        ax.annotate('', xy=(floor_min - 0.1, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=3.0, shrinkA=0, shrinkB=0))
        ax.annotate('', xy=(floor_max + 0.1, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=3.0, shrinkA=0, shrinkB=0))

        for k in visible_range:
            shift = k * self.period_width
            for i, h in enumerate(self.slit_heights): 
                x_pos = slit_x_locations[i] + shift
                ax.plot([x_pos, x_pos], [0, h], 'k-', linewidth=3.0)

        ax.set_aspect('equal', adjustable='box')
        ax.set_ylim(-0.2, y_max)
        ax.set_xlim(floor_min - 0.25, floor_max + 0.25)
        
        plt.show()

if __name__ == '__main__':
    comb = Plotter(slit_heights=[1, 0.5, 1.5, 2], period_width=np.pi)
    comb.plot(show_periods=3)