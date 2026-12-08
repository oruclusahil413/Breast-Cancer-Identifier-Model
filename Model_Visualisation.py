import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from Gradient import Gradient_Descend


def Visualise_Cost_LP(J_cost, Num):
    plt.figure(figsize=(8, 5))
    sns.lineplot(
        x=Num,
        y=J_cost,
        color="#12436D",
        marker="o",
        linewidth=2,
    )
    plt.title("Cost vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Cost J(w, b)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def Visualise_Learning_Rate(X, Y, num_of_iterations, reg_lambda):
    learning_rates = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1]

    fig, axes = plt.subplots(3, 3, figsize=(21, 15))
    axes = axes.flatten()

    min_cost = float("inf")
    best_alpha = learning_rates[0]
    best_idx = 0

    for idx, lr in enumerate(learning_rates):
        w_init = np.zeros(X.shape[1])
        b_init = 0.0

        _, _, J_cost, Num = Gradient_Descend(
            w_init, b_init, X, Y, num_of_iterations, lr, reg_lambda
        )

        if J_cost[-1] < min_cost:
            min_cost = J_cost[-1]
            best_alpha = lr
            best_idx = idx

        sns.lineplot(
            x=Num,
            y=J_cost,
            color="#12436D",
            marker="o",
            ax=axes[idx],
        )
        axes[idx].set_title(f"alpha = {lr} (Last Cost: {J_cost[-1]:.4f})")
        axes[idx].set_xlabel("Iteration")
        axes[idx].set_ylabel("Cost")
        axes[idx].grid(True, alpha=0.3)

    # Highlight the winning subplot title in green
    axes[best_idx].set_title(
        f"BEST: alpha = {best_alpha} (Last Cost: {min_cost:.4f})",
        color="green",
        fontweight="bold",
    )

    plt.tight_layout()
    plt.show()

    return best_alpha