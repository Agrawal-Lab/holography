import numpy as np
import matplotlib
matplotlib.use('agg')  # Use non-interactive backend for plotting
import matplotlib.pyplot as plt
import os 
import pandas as pd
import matplotlib.animation as animation


# from tester import Xj, Yj

class Phase_mask:

    def __init__(self, N, pixel_pitch, wavelength, focal_length,
                 trap_nx, trap_ny, trap_pitch_x, trap_pitch_y):
        self.N = N
        self.pixel_pitch = pixel_pitch
        self.wavelength = wavelength
        self.focal_length = focal_length
        self.trap_nx = trap_nx
        self.trap_ny = trap_ny
        self.trap_pitch_x = trap_pitch_x
        self.trap_pitch_y = trap_pitch_y

        self.uniformities = []
        self.efficiencies = []

        self.weights = []


        
        slm_axis = (np.arange(self.N) - self.N // 2) * self.pixel_pitch
        self.Xj_m, self.Yj_m = np.meshgrid(slm_axis, slm_axis)

    def generate_tweezer_coords(self):
        width = (self.trap_nx - 1) * self.trap_pitch_x
        height = (self.trap_ny - 1) * self.trap_pitch_y
        
        x = np.linspace(-width/2, width/2, self.trap_nx)
        y = np.linspace(-height/2, height/2, self.trap_ny)
        xm, ym = np.meshgrid(x, y)
        
        self.xm = xm.flatten()
        self.ym = ym.flatten()
        return self.xm, self.ym
    

    def intialised_mask(self, xm , ym):
        M = len(xm)
        SR_sum = np.zeros((self.N, self.N), dtype=complex)
        for m in range(M):
            theta_m = np.random.uniform(0, 2 * np.pi)
            delta_m = (2 * np.pi / (self.wavelength * self.focal_length)) * (self.Xj_m * xm[m] + self.Yj_m * ym[m])
            SR_sum += np.exp(1j * (delta_m + theta_m))

        self.phi_initial = np.angle(SR_sum)
        self.weights_initial = np.ones(M)

        return self.phi_initial, self.weights_initial
    
    
    def GSW_iterations(self, K):
        self.intialised_mask(self.xm, self.ym)
        self.K = K
        self.trap_idx_x = (self.xm / (self.wavelength * self.focal_length) * self.N + self.N // 2).astype(int) % self.N
        self.trap_idx_y = (self.ym / (self.wavelength * self.focal_length) * self.N + self.N // 2).astype(int) % self.N
        phi = self.phi_initial
        for k in range(K):
            # Forward: FFT to trap plane (fftshift to centre DC)
            slm_field = np.exp(1j * phi)
            trap_plane = np.fft.fftshift(np.fft.fft2(slm_field))
            Vm = trap_plane[self.trap_idx_y, self.trap_idx_x]

            W_trap_grid = self.weights_initial.reshape(self.trap_ny, self.trap_nx)
            self.weights.append(W_trap_grid.copy())

            # Update weights
            amp = np.abs(Vm)
            self.weights_initial *= np.mean(amp) / (amp + 1e-10)

            # Build sparse phasor map and center
            A = np.zeros((self.N, self.N), dtype=complex)
            A[self.trap_idx_y, self.trap_idx_x] = self.weights_initial * Vm / (np.abs(Vm) + 1e-10)

            # Backward: IFFT (ifftshift to undo centring before IFFT)
            phi = np.angle(np.fft.ifft2(np.fft.ifftshift(A)))

            # Metrics

            I = np.abs(Vm) ** 2
            e = np.sum(I)
            u = 1 - (np.max(I) - np.min(I)) / (np.max(I) + np.min(I))

            self.uniformities.append(u)
            self.efficiencies.append(e)
            self.iterations = np.arange(1, self.K+1,1)

        self.weights /= np.mean(self.weights)
        self.weight_history = np.array([w.flatten() for w in self.weights])
        self.weight_history /= self.weight_history.mean(axis=1, keepdims=True)
        df_iteration_data = pd.DataFrame({
            'iteration': self.iterations,
            'uniformity': self.uniformities,   
            'efficiency': self.efficiencies
        })
        df_iteration_data.to_csv("sim_data/gsw_iterations.csv", index=False)
    
        # Output
        self.phi_out = np.round((phi + np.pi) / (2 * np.pi) * 255).astype(np.uint8)

        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        axs[0].imshow(self.phi_out, cmap='gray')
        axs[0].set_title('SLM Phase Pattern')
        trap_intensity = np.zeros((self.N, self.N))
        trap_intensity[self.trap_idx_y, self.trap_idx_x] = np.abs(trap_plane[self.trap_idx_y, self.trap_idx_x])**2
        axs[1].imshow(trap_intensity, cmap='viridis')
        axs[1].set_title('Trap Plane Intensity')
        plt.savefig("plots/gsw_results.png", dpi=300)
        plt.show()
        

        return self.phi_out

    def animate_weights(self):
        fig, ax = plt.subplots(figsize=(6, 4))

        im = ax.imshow(self.weights[0], cmap='viridis', aspect='auto', vmin=0, vmax=np.max(self.weights))
        cbar = fig.colorbar(im, ax=ax, label='Weight Value')

        ax.set_title("Weights Over Iterations") 
        ax.set_xlabel("x trap index")
        ax.set_ylabel("y trap index")

        def update(frame):
            im.set_data(self.weights[frame])
            ax.set_title(f"Iteration {frame}")
            return [im]
        ani = animation.FuncAnimation(fig, update, frames=len(self.weights), blit=True)
        ani.save("plots/weights.gif", writer="pillow", fps=5)
        plt.close()

        return


    def plot_uniformity_efficiency(self):
        fig, ax1 = plt.subplots(figsize=(8, 5))

        color = 'blue'
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Uniformity', color=color)
        ax1.plot(self.iterations, self.uniformities, 'o-',linewidth=0.5,alpha=0.5, markersize = 3,color=color, label='Uniformity')
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.legend(loc='center right')

        ax2 = ax1.twinx()  
        color = 'red'
        ax2.set_ylabel('Efficiency', color=color)  
        ax2.plot(self.iterations, self.efficiencies, 'o-',linewidth=0.5, markersize = 3,alpha=0.5, color=color, label='Efficiency')
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.legend(loc='lower right')

        plt.title("Uniformity and Efficiency Evolution")
        plt.savefig("plots/uniformity_efficiency.png", dpi=300)
        plt.show()
        return


    def plot_weight_evolution(self):    
        fig, ax = plt.subplots(figsize=(6, 4))
        for w in range(0, len(self.weight_history), 5):
            ax.plot(self.weight_history[w], alpha=0.5)
        ax.set_aspect('auto')
        plt.savefig('plots/weights_over_iterations_line.png', dpi=300)
        return

    def log_run(self, phase_mask_variables):
        log_params = {
            "phase_mask_variables": phase_mask_variables,
            "sim_iterations": self.K
        }
        return self.log_params

    def preview_traps(self):
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        ax.scatter(self.xm, self.ym, color='red', s=10)
        ax.set_title("Target Trap Positions")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect('equal')
        plt.grid(True, alpha=0.3)
        plt.savefig("plots/trap_positions.png", dpi=300)
        plt.show()
        return





