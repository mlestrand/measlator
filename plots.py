import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def contact_heatmap(C, grades, classes_per_grade, title):
    """Heatmap of contacts per student per day, one cell for each pair of classes."""
    n = len(C)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    image = ax.pcolormesh(np.ma.masked_equal(C, 0), cmap=cmap, norm=LogNorm(vmin=0.001, vmax=15), edgecolors="lightgray", linewidth=0.3)
    ax.set_aspect("equal")
    if n <= 18:
        for i in range(n):
            for j in range(n):
                ax.text(j + 0.5, i + 0.5, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7 if n > 9 else 9, color="white" if C[i, j] > 1 else "black")
        ticks = [i + 0.5 for i in range(n)]
        names = [f"{g}{chr(65 + a)}" if classes_per_grade > 1 else g for g in grades for a in range(classes_per_grade)]
    else:
        ticks = [i * classes_per_grade + classes_per_grade / 2 for i in range(len(grades))]
        names = grades
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Contact class")
    ax.set_ylabel("Student class")
    ax.set_title(title)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.8, label="Contacts per student per day", ticks=[0.001, 0.01, 0.1, 1, 10], format="%g")
    colorbar.minorticks_off()
    fig.tight_layout()
    return fig


def plot_infectious(t, lines, title):
    """Plot infectious students over time, one line per (label, values) pair in lines."""
    fig, ax = plt.subplots()
    for label, infectious in lines:
        ax.plot(t, infectious, label=label)
    ax.set_title(title)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Infectious students in the school")
    ax.legend()
    return fig

def plot_infections_boxplot(scenario_infections, title='Total infections per scenario'):
    names = [name for name, _ in scenario_infections]
    data = [inf for _, inf in scenario_infections]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, showmeans=True)
    ax.set_xticklabels(names)        
    ax.set_ylabel('Total infections')
    ax.set_title(title)
    ax.grid(True, axis='y', alpha=0.3)

    #Overlay the individual runs so the shape of the distribution is visible
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=6, alpha=0.25, color='gray')

    return fig

def plot_runs(t, curves, title, n_runs=10, seed=0, show_mean=True,
              infections=None, only_outbreaks=False, min_cases=3, index_cases=1):
    """Plot infectious students over time for randomly chosen individual runs.

    t              : time array, shape (n_steps,)
    curves         : array of shape (n_reps, n_steps), one row per run
    n_runs         : how many runs to draw
    seed           : fixes which runs are picked, so the plot is reproducible
    show_mean      : overlay the mean of all runs as a thick black line
    infections     : total new infections per run, needed if only_outbreaks=True
    only_outbreaks : pick only from runs that reach min_cases total cases
    """
    rng = np.random.default_rng(seed)

    pool = np.arange(len(curves))
    if only_outbreaks:
        if infections is None:
            raise ValueError("only_outbreaks=True needs the infections array")
        pool = np.flatnonzero(np.asarray(infections) + index_cases >= min_cases)
        if len(pool) == 0:
            raise ValueError("no runs reached the outbreak threshold")

    chosen = rng.choice(pool, size=min(n_runs, len(pool)), replace=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i in chosen:
        ax.plot(t, curves[i], color='gray', linewidth=1, alpha=0.7)
    if show_mean:
        ax.plot(t, curves.mean(axis=0), color='black', linewidth=2.5,
                label=f"mean of all {len(curves)} runs")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Infectious students in the school")
    ax.grid(True, alpha=0.3)
    return fig