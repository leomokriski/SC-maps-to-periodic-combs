import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_jacobi

class Solver:
    def __init__(self, slit_heights, period_width):
        self.target_heights = np.array(slit_heights)
        self.num_slits = len(slit_heights)
        self.period_width = period_width
        # We assume uniform target spacing for now, but this could be customized
        self.target_spacings = np.full(self.num_slits, period_width / self.num_slits)
        
        # Precompute alphas for N slits
        # Pattern per slit: [Base (0.5), Tip (2.0), Base (0.5)]
        self.alphas = []
        for i in range(self.num_slits):
            self.alphas.extend([0.5, 2.0, 0.5])
        self.alphas = np.array(self.alphas)

    def get_prevertices(self, params):
        """Reconstructs prevertices from interval parameters."""
        params = np.abs(params) # Enforce positivity
        intervals = []
        for i in range(self.num_slits):
            # Symmetric slit assumption: [width, width, gap]
            # This ensures the Tip is exactly in the middle of the two Bases in the w-plane
            intervals.extend([params[2*i], params[2*i], params[2*i+1]])
            
        # Normalize to exactly PI (Canonical Period)
        total_interval = np.sum(intervals)
        if total_interval < 1e-15: total_interval = 1.0 # Safety
        
        scale = np.pi / total_interval
        norm_intervals = np.array(intervals) * scale
        
        # Cumulative sum to get positions 0 < x < pi
        points = np.cumsum(norm_intervals)
        # Prevertices must include 0 at the start
        return np.concatenate(([0], points[:-1]))

    def smooth_derivative(self, z_nodes, prevertices, exclude_idx_L, exclude_idx_R):
        """
        Evaluates the 'smooth part' of the derivative function.
        f'(z) = Smooth(z) * (z-a)^(alpha-1) * (b-z)^(beta-1)
        """
        z = np.atleast_1d(z_nodes)
        log_val = np.zeros_like(z, dtype=float)
        
        for i, theta in enumerate(prevertices):
            exponent = self.alphas[i] - 1.0
            
            # Distance : |sin(z - theta)|
            sin_dist = np.abs(np.sin(z - theta))
            
            # If this prevertex is one of our integration endpoints, remove the singularity
            # by dividing out the linear term |z-theta|.
            # We use the fact that sin(x)/x -> 1 as x -> 0.
            if i == exclude_idx_L or i == exclude_idx_R:
                linear_dist = np.abs(z - theta)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = sin_dist / linear_dist
                    # If dist is tiny, ratio is 1.0. Otherwise calc ratio.
                    val = np.where(linear_dist < 1e-12, 1.0, ratio)
                    term = np.log(val)
            else:
                # Normal singularity handling
                term = np.log(np.maximum(sin_dist, 1e-20))
                
            log_val += exponent * term
            
        return np.exp(log_val)

    def gauss_jacobi_integrate(self, p1, p2, idx1, idx2, prevertices):
        """
        Integrates from p1 to p2 using Gauss-Jacobi Quadrature.
        idx1, idx2: Indices of prevertices at p1 and p2 (or None if not a singularity).
        """
        # Determine singularity exponents
        # If idx is None (e.g. 0 or pi boundary), alpha-1 = 0 (no singularity)
        beta_p = (self.alphas[idx1] - 1.0) if idx1 is not None else 0.0
        alpha_p = (self.alphas[idx2] - 1.0) if idx2 is not None else 0.0
        
        # Get nodes and weights for interval [-1, 1]
        # 10 points is usually sufficient for high precision
        x, w = roots_jacobi(10, alpha_p, beta_p)

        # Map nodes to [p1, p2]
        slope = (p2 - p1) / 2.0
        intercept = (p1 + p2) / 2.0
        z_nodes = slope * x + intercept
        
        # Evaluate smooth part
        smooth_vals = self.smooth_derivative(z_nodes, prevertices, idx1, idx2)
        
        # Scale integral
        scale = np.power(slope, alpha_p + beta_p + 1.0)
        
        return scale * np.sum(w * smooth_vals)

    def compute_geometry(self, prevertices):
        """
        Computes the unscaled physical dimensions (heights and spacings)
        based on the current prevertices.
        """
        calc_h = []
        calc_s = []
        
        for i in range(self.num_slits):
            # Index of Base1 for slit i
            idx_base = 3*i
            idx_tip = 3*i + 1
            idx_base2 = 3*i + 2
            
            # 1. Height Integral: Base1 -> Tip
            h = self.gauss_jacobi_integrate(
                prevertices[idx_base], prevertices[idx_tip], 
                idx_base, idx_tip, prevertices)
            calc_h.append(h)
            
            # 2. Spacing Integral: Base2 -> Next Base1
            if i < self.num_slits - 1:
                # Standard gap between slits
                s = self.gauss_jacobi_integrate(
                    prevertices[idx_base2], prevertices[idx_base2 + 1], 
                    idx_base2, idx_base2 + 1, prevertices)
            else:
                # WRAP AROUND CASE: Last Base2 -> PI ... 0 -> First Base1
                # Neither PI nor 0 are singularities in the alpha list, so we pass None
                s1 = self.gauss_jacobi_integrate(
                    prevertices[idx_base2], np.pi, 
                    idx_base2, None, prevertices)
                
                s2 = self.gauss_jacobi_integrate(
                    0.0, prevertices[0], 
                    None, 0, prevertices)
                s = s1 + s2
                
            calc_s.append(s)
            
        return np.array(calc_h), np.array(calc_s)

    def solve(self):
        print(f"Solving for {self.num_slits} slits (Gauss-Jacobi)...")
        
        # Initial Guess: Evenly spaced intervals
        # 2*N parameters: [width, gap] for each slit
        initial_guess = np.ones(2 * self.num_slits) 
        
        def objective(params):
            # 1. Reconstruct Prevertices
            curr_prev = self.get_prevertices(params)
            
            # 2. Compute Unscaled Geometry
            h_raw, s_raw = self.compute_geometry(curr_prev)
            
            # 3. Calculate C (Global Scale Factor)
            # The sum of spacings must equal the physical period width
            total_s = np.sum(s_raw)
            if total_s < 1e-12: total_s = 1.0
            C = self.period_width / total_s

            # 4. Compute Residuals (Errors)
            # We want (Calculated * C) to equal Target
            err_h = (h_raw * C) - self.target_heights
            err_s = (s_raw * C) - self.target_spacings
            
            # Return combined errors
            return np.concatenate((err_h, err_s))

        # Run Optimization
        res = least_squares(objective, initial_guess, 
                            bounds=(0, np.inf), # Parameters must be positive
                            ftol=1e-10, xtol=1e-10, verbose=0)
        
        if not res.success:
            print(f"WARNING: Optimization did not fully converge. Message: {res.message}")
        
        # Final Calculation
        final_prev = self.get_prevertices(res.x)
        _, s_final = self.compute_geometry(final_prev)
        total_s = np.sum(s_final)
        C = self.period_width / total_s
        
        print("Optimization Finished.")
        return final_prev, C

# --- VALIDATION ---
if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    print("\n=== RUNNING SOLVER VALIDATION TESTS ===\n")

    def run_test(name, heights, width):
        print(f"TEST: {name}")
        print(f"Targets: {heights}, Width: {width}")
        
        solver = Solver(slit_heights=heights, period_width=width)
        prevertices, C = solver.solve()
        
        # Verification
        calc_h_raw, calc_s_raw = solver.compute_geometry(prevertices)
        calc_heights = calc_h_raw * C
        calc_spacings = calc_s_raw * C
        
        err_h = np.max(np.abs(calc_heights - np.array(heights)))
        err_s = np.max(np.abs(calc_spacings - (width/len(heights))))
        
        print(f"Calc Heights:  {calc_heights}")
        print(f"Calc Spacings: {calc_spacings}")
        print(f"Max Height Err:  {err_h:.2e}")
        print(f"Max Spacing Err: {err_s:.2e}")
        print(f"Constant C:      {C:.4f}")
        print("-" * 40 + "\n")
