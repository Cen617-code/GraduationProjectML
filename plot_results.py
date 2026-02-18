import deepxde as dde
import matplotlib.pyplot as plt
import numpy as np
import os

def main():
    # Check if data files exist
    if not os.path.exists("loss.dat"):
        print("Error: loss.dat not found.")
        return

    # Load loss history
    loss_history = np.loadtxt("loss.dat")
    steps = loss_history[:, 0]
    loss_train = np.sum(loss_history[:, 1:], axis=1) # Sum of all losses

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.semilogy(steps, loss_train, label="Train Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()

    # Load test data (prediction vs exact)
    if os.path.exists("test.dat"):
        test_data = np.loadtxt("test.dat")
        # test.dat format: x, t, y_exact, y_pred
        # Sort by x for plotting a specific time slice, e.g., t=0.5
        
        # Let's plot the solution at t=0.5
        t_target = 0.5
        mask = np.isclose(test_data[:, 1], t_target, atol=0.01)
        if np.any(mask):
            subset = test_data[mask]
            indices = np.argsort(subset[:, 0])
            sorted_subset = subset[indices]
            
            plt.subplot(1, 2, 2)
            plt.plot(sorted_subset[:, 0], sorted_subset[:, 2], 'k-', label="Exact")
            plt.plot(sorted_subset[:, 0], sorted_subset[:, 3], 'r--', label="Predicted")
            plt.xlabel("x")
            plt.ylabel("Temperature")
            plt.title(f"Solution at t={t_target}")
            plt.legend()
        else:
            print(f"No test points found near t={t_target}")

    plt.savefig("demo_results.png")
    print("✅ Plot saved to demo_results.png")

if __name__ == "__main__":
    main()
