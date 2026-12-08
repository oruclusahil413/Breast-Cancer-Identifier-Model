import pandas as pd
from Data_Cleaning import df
import matplotlib.pyplot as plt
import seaborn as sns

def PairComparisoVisualisation():
    pairs = [
        ("radius_mean", "texture_mean"),
        ("radius_worst", "concave points_worst"),
        ("area_worst", "smoothness_worst"),
        ("perimeter_worst", "concavity_worst"),
        ("compactness_mean", "symmetry_mean"),
        ("radius_mean", "fractal_dimension_mean"),
        ("texture_worst", "area_mean"),
        ("concave points_mean", "concavity_mean"),
        ("radius_se", "area_se")
    ]

    fig, axes = plt.subplots(3, 3, figsize=(20, 13))
    axes=axes.flatten()

    for idaxes,(x_data,y_data) in enumerate(pairs):

        if idaxes % 4 ==0:
            Palette="muted"
        elif idaxes % 3 ==1:
            Palette="tab10"
        else:
            Palette="Set1"

        sns.scatterplot(data=df,
                        x=x_data,y=y_data,
                        hue="diagnosis",palette=Palette,
                        alpha=1,ax=axes[idaxes])

        axes[idaxes].set_title(f"{x_data} vs {y_data}")

    plt.tight_layout()
    plt.show()


def LambdaVisualisation(J, Number, coarse_lambdas):
    figs, axes = plt.subplots(2, 3, figsize=(20, 13))
    axes = axes.flatten()

    for idx, (lambdas, Num, j) in enumerate(
            zip(
                coarse_lambdas, Number, J)):

        sns.lineplot(
            x=Num,
            y=j,
            color="#12436D",
            marker="o",
            ax=axes[idx],
            linewidth=4
        )
        axes[idx].set_title(f"LAMBDA = {lambdas})")
        axes[idx].set_xlabel("Iteration")
        axes[idx].set_ylabel("Cost J(w, b)")
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
