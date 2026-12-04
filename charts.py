"""Part C, Task 5: chart-drawing functions. Each returns a matplotlib Figure; nothing is saved to disk.
Every title states the finding with its number, computed from the data passed in."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities (closed tickets) as bars, y-axis from 0, no legend."""
    closed = tickets[tickets["resolution_hours"].notna()]
    means = closed[closed["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#4c72b0")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours (closed tickets)")
    slow, fast = means.idxmax(), means.idxmin()
    ax.set_title("%s is slowest at %.1f h, %.1f h more than %s"
                 % (slow, means[slow], means[slow] - means[fast], fast))
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours (closed tickets)."""
    x = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(x, bins=30, color="#55a868", edgecolor="white")
    ax.axvline(x.median(), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title("Right-skewed: median %.1f h, mean %.1f h, %d%% of tickets over 24 h"
                 % (x.median(), x.mean(), round(100 * (x > 24).mean())))
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    num = features.select_dtypes(include="number")
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    fig.colorbar(im, ax=ax, shrink=0.8)
    # retention_offer_declined is recorded during cancellation (a leak, see Part D), so it is not a finding
    target = corr["churned"].drop(["churned", "retention_offer_declined"], errors="ignore")
    top = target.abs().idxmax()
    ax.set_title("Strongest usable link to churn: %s (r = %.2f)" % (top, target[top]))
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import pandas as pd
    t = pd.read_csv("data/clean/tickets.csv")
    f = pd.read_csv("outputs/subscriber_features.csv")
    for fig in (chart_city_bar(t), chart_resolution_hist(t), chart_corr_heatmap(f)):
        print(fig.axes[0].get_title())
        plt.close(fig)
