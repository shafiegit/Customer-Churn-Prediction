import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from .data import REPORT

TEAL, NAVY, ORANGE = "#087e79", "#193451", "#c65128"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "text.color": NAVY})


def save(fig, name):
    path = REPORT / "figures"
    path.mkdir(exist_ok=True)
    fig.tight_layout(pad=2)
    fig.savefig(path / name, dpi=155, bbox_inches="tight")
    plt.close(fig)


def explore(x, y):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, names in zip(axes, [None, "complains", "tariff_plan"],
                              [["Stayed", "Churned"], ["No", "Yes"], ["Prepaid", "Contract"]]):
        groups = y.groupby(x[key]) if key else y.groupby(y)
        rates = groups.mean() if key else y.value_counts(normalize=True).sort_index()
        bars = ax.bar(names, rates, color=[TEAL, ORANGE], width=.6)
        ax.bar_label(bars, labels=[f"{v:.1%}\nn={n}" for v, n in zip(rates, groups.size())])
        ax.set_ylim(0, 1.12)
        ax.set_yticks([])
        ax.set_title({None: "Training cohort", "complains": "Churn by complaint",
                      "tariff_plan": "Churn by plan"}[key])
    save(fig, "cohort.png")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, label in zip(axes, ["seconds_of_use", "frequency_of_sms", "subscription_length"],
                              ["Call seconds", "SMS count", "Subscription months"]):
        bins = np.linspace(0, x[key].max(), 25)
        for flag, color, name in [(0, TEAL, "Stayed"), (1, ORANGE, "Churned")]:
            data = x.loc[y == flag, key]
            ax.hist(data, bins=bins, weights=np.ones(len(data))/len(data),
                    histtype="step", linewidth=2, label=name, color=color)
        ax.set_title(label)
    axes[0].set_ylabel("Fraction within outcome")
    axes[0].legend()
    save(fig, "usage.png")


def diagnostics(table, y, p, winner):
    fig, ax = plt.subplots(figsize=(9, 4))
    idx = np.arange(len(table))
    ax.barh(idx+.17, table.train_ap, .32, color=NAVY, label="Train")
    ax.barh(idx-.17, table.mean_ap, .32, xerr=table.sd_ap, color=TEAL, label="Validation ± 1 SD")
    ax.set_yticks(idx, table.model)
    ax.set(xlim=(0, 1.05), xlabel="Average precision", title="Generalization across five folds")
    ax.legend(loc="lower right")
    save(fig, "comparison.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    ConfusionMatrixDisplay.from_predictions(y, p >= .5, display_labels=["Stay", "Churn"],
                                            cmap="BuGn", colorbar=False, ax=axes[0])
    RocCurveDisplay.from_predictions(y, p, ax=axes[1], color=TEAL, name="ROC")
    axes[1].plot([0, 1], [0, 1], "--", color=NAVY)
    PrecisionRecallDisplay.from_predictions(y, p, ax=axes[2], color=TEAL, name="PR")
    axes[2].axhline(y.mean(), ls="--", color=NAVY)
    fig.suptitle(winner + "  /  Held-out customers", weight="bold")
    save(fig, "test.png")
