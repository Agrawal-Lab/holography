import gerchberg_saxton
import yaml
import os
import matplotlib.animation as animation
import numpy as np
import matplotlib.pyplot as plt 

files = ["plots", "logs", "sim_data"]

def preview_traps(xm, ym):
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.scatter(xm, ym, color='red', s=10)
    ax.set_title("Target Trap Positions (Meters)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect('equal')
    plt.grid(True, alpha=0.3)
    plt.show()
    plt.savefig("plots/trap_positions.png", dpi=300)

def main():
    for f in files:
        if not os.path.exists(f):
            os.makedirs(f)

    with open("phase_mask_variables.yaml", "r") as f:
        config_variables = yaml.safe_load(f)

    test = gerchberg_saxton.Phase_mask(**config_variables)

    test.generate_tweezer_coords()
    test.preview_traps()
    test.GSW_iterations(K=50)
    plt.close()

    ## some plotting 
    # test.animate_weights()
    test.plot_weight_evolution()
    test.plot_uniformity_efficiency()
        
    return

if __name__ == "__main__":
    main()