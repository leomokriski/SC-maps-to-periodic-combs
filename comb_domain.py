import numpy as np
import matplotlib.pyplot as plt

# currently i have this so that user can specify:
# - period length
# - number of slits in a period
# - number of periods to be computed
# - the height of the slits (which can be a function of x in the form of a string)
# - whether the height function applies globally or periodically

# possible future directions:
# - vary the spacing of the slits both within the period and in general based on position
# - change the angle of the slit 
# - allow the period to increase or decrease based on position




class CombDomain():
    def __init__(self, num_slits, slit_heights, period, num_periods, global_profile):
        self.num_slits = num_slits
        self.height_func = lambda x: max(0, eval(str(slit_heights)))
        self.period = period
        self.num_periods = num_periods
        self.global_profile = global_profile

    def vertices(self):
        if self.global_profile == True:
            vertices = []
            for i in range(self.num_slits * self.num_periods +1):
                base = complex(i * (self.period / self.num_slits) - self.period * self.num_periods / 2, 0)
                tip = complex(i * (self.period / self.num_slits) - self.period * self.num_periods / 2, self.height_func(i * (self.period / self.num_slits)- self.period * self.num_periods / 2))
                vertices.extend([base, tip, base])
        else:
            vertices = []
            for i in range(self.num_slits * self.num_periods +1):
                base = complex(i * (self.period / self.num_slits) - self.period * self.num_periods / 2, 0)
                tip = complex(i * (self.period / self.num_slits) - self.period * self.num_periods / 2, self.height_func(np.mod(i, self.num_slits) * (self.period / self.num_slits)))
                vertices.extend([base, tip, base])
        return vertices

    def matlab_format(self):
        vertices = self.vertices()
        angles = []
        for i in range(self.num_slits * self.num_periods + 1):
            angles.append(0.5)
            angles.append(2)
            angles.append(0.5)
        vertices.append(complex(np.inf, 0))
        angles.append(-1)
        return vertices, angles

    def plot(self):
        vertices = self.vertices()
        x_vals = [v.real for v in vertices]
        y_vals = [v.imag for v in vertices]

        plt.figure()
        plt.plot(x_vals, y_vals, color='black', linewidth=2) # explicit color for consistency with arrows
        plt.grid(True, linestyle='--', linewidth=0.8, alpha=0.6)
        plt.gca().set_axisbelow(True)

        # Determine limits
        max_height = max(y_vals) if y_vals else 1.0
        if max_height == 0:
            max_height = 1.0
            
        plt.ylim(-max_height * 0.05, 1.5 * max_height)
        
        # Add arrows to indicate extension
        if x_vals:
            start_x = x_vals[0] + 0.1
            end_x = x_vals[-1] - 0.1
            
            # Arrow parameters
            arrow_dx = self.period / 4.0
            x_pad = arrow_dx

            # Include arrows inside view limits so both tips remain visible.
            plt.xlim(start_x - x_pad, end_x + x_pad)
            
            # Use endpoint-anchored annotations so arrows stay aligned with y=0.
            plt.annotate(
                '',
                xy=(start_x - arrow_dx, 0),
                xytext=(start_x, 0),
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.8, mutation_scale=10),
                annotation_clip=False
            )
            
            plt.annotate(
                '',
                xy=(end_x + arrow_dx, 0),
                xytext=(end_x, 0),
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.8, mutation_scale=10),
                annotation_clip=False
            )

        plt.ylabel('Imaginary Axis')
        plt.xlabel('Real Axis')
        plt.show()

    def slit_heights(self):
        slit_heights = []
        for i in range(self.num_slits * self.num_periods +1):
            slit_heights.append(float(self.height_func(i * (self.period / self.num_slits) - self.period * self.num_periods / 2)))
        return slit_heights


# sine wave profile
comb = CombDomain(num_slits=4, slit_heights='np.sin(x)', period=2*np.pi, num_periods=4, global_profile=True)
comb.plot()