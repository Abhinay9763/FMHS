import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================
LATTICE_SIZE = 100        # Size of the NxN lattice
H_MAX = 2.0              # Maximum external magnetic field
H_STEP = 0.1            # Step size for sweeping H
TEMPERATURE = 1.5        # System temperature (Lower temp = sharper hysteresis)
J = 1.0                  # Exchange interaction constant
MC_STEPS_PER_FRAME = 1  # Monte Carlo sweeps per H-field step
# ==========================================

def initialize_lattice(size):
    """Initializes a random lattice of +1 and -1 spins."""
    return np.random.choice([-1, 1], size=(size, size))

def get_energy_diff(lattice, i, j, H):
    """Calculates the energy difference if the spin at (i, j) is flipped."""
    size = lattice.shape[0]
    S = lattice[i, j]
    
    top = lattice[(i - 1) % size, j]
    bottom = lattice[(i + 1) % size, j]
    left = lattice[i, (j - 1) % size]
    right = lattice[i, (j + 1) % size]
    
    sum_neighbors = top + bottom + left + right
    
    dE = 2 * S * (J * sum_neighbors + H)
    return dE

def metropolis_sweep(lattice, H, temp):
    """Performs one full Metropolis-Hastings sweep over the lattice."""
    size = lattice.shape[0]
    for _ in range(size * size):
        i = np.random.randint(0, size)
        j = np.random.randint(0, size)
        
        dE = get_energy_diff(lattice, i, j, H)
        
        if dE < 0 or np.random.rand() < np.exp(-dE / temp):
            lattice[i, j] *= -1

def run_simulation():
    lattice = initialize_lattice(LATTICE_SIZE)
    
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.canvas.manager.set_window_title("Ferromagnetic Hysteresis Simulation")
    
    im = ax1.imshow(lattice, cmap='gray', vmin=-1, vmax=1)
    ax1.set_title("Magnetic Domains (Lattice)")
    ax1.axis('off')
    
    ax2.set_xlim(-H_MAX - 0.5, H_MAX + 0.5)
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_xlabel("External Field (H)")
    ax2.set_ylabel("Average Magnetization (B)")
    ax2.set_title("B-H Hysteresis Loop")
    ax2.grid(True)
    
    line, = ax2.plot([], [], 'r-', lw=2)
    
    H_values = []
    B_values = []

    sweep_up1 = np.arange(0, H_MAX, H_STEP)
    sweep_down = np.arange(H_MAX, -H_MAX, -H_STEP)
    sweep_up2 = np.arange(-H_MAX, H_MAX + H_STEP, H_STEP)
    
    H_schedule = np.concatenate([sweep_up1, sweep_down, sweep_up2])
    
    print("Starting simulation... Close the plot window to stop.")
    
    for current_H in H_schedule:
        for _ in range(MC_STEPS_PER_FRAME):
            metropolis_sweep(lattice, current_H, TEMPERATURE)
            
        current_B = np.mean(lattice)
        
        H_values.append(current_H)
        B_values.append(current_B)
        
        im.set_data(lattice)
        line.set_data(H_values, B_values)
        
        plt.draw()
        plt.pause(0.01)
        
        if not plt.fignum_exists(fig.number):
            break

    print("Simulation sweep complete. Showing final plot.")
    plt.ioff()
    if plt.fignum_exists(fig.number):
        plt.show()

if __name__ == "__main__":
    run_simulation()
