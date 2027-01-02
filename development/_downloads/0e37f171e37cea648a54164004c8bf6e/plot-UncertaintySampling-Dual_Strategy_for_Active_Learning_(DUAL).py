"""
Dual Strategy for Active Learning
=================================
"""

# %%
# **Idea:** DUAL is simple meta-policy that switches between two base query strategies instead of only combining their scores.

# %%
# | **Google Colab Note**: If the notebook fails to run after installing the
#   needed packages, try to restart the runtime (Ctrl + M) under
#   Runtime -> Restart session.
#
# .. image:: https://colab.research.google.com/assets/colab-badge.svg
#    :target: https://colab.research.google.com/github/scikit-activeml/scikit-activeml.github.io/blob/gh-pages/development/generated/sphinx_gallery_notebooks//1-pool-classification/plot-UncertaintySampling-Dual_Strategy_for_Active_Learning_(DUAL).ipynb
#
# | **Notebook Dependencies**
# | Uncomment the following cell to install all dependencies for this
#   tutorial.

# !pip install scikit-activeml

# %%
import numpy as np
from matplotlib import pyplot as plt, animation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

from skactiveml.utils import MISSING_LABEL, is_labeled, simple_batch
from skactiveml.visualization import (
    plot_decision_boundary,
    plot_contour_for_samples,
)

from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from skactiveml.classifier import SklearnClassifier
from skactiveml.pool import UncertaintySampling

random_state = np.random.RandomState(0)

# Build a dataset.
X_true, y_clusters = make_blobs(
    n_samples=400,
    n_features=2,
    centers=[[0, 1], [-3, 0.5], [-1, -1], [2, 1], [1, -0.5]],
    cluster_std=0.7,
    random_state=random_state,
)
y_true = y_clusters % 2

X_pool, X_test, y_pool, y_test = train_test_split(
    X_true, y_true, test_size=0.25, random_state=random_state
)

X = X_pool
y = np.full(shape=y_pool.shape, fill_value=MISSING_LABEL)

# Initialise the classifier.
clf = SklearnClassifier(
    LogisticRegression(), classes=np.unique(y_true), random_state=random_state
)
# Initialise the query strategy.
qs = UncertaintySampling(method="least_confident", random_state=random_state)
gmm = GaussianMixture(
    init_params="kmeans", n_components=5, random_state=random_state
)
gmm.fit(X)
density = np.exp(gmm.score_samples(X))
delta = 0.1
u_max = -np.inf
switching_point = False

# Preparation for plotting.
class_cmap = ListedColormap(["#2a78d6", "#1baf7a"])
selection_color = "#eb6834"
line_color = "#222832"
utility_cmap, utility_alpha = "Purples", 0.35
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

fig, (ax, ax_curve) = plt.subplots(
    2, 1, figsize=(6.4, 6.4), height_ratios=[3, 1]
)
fig.subplots_adjust(left=0.11, right=0.9, bottom=0.08, top=0.93, hspace=0.38)
margin = 0.05 * (X.max(axis=0) - X.min(axis=0))
feature_bound = [X.min(axis=0) - margin, X.max(axis=0) + margin]
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
colorbar = fig.colorbar(
    ScalarMappable(Normalize(0, 1), utility_cmap),
    ax=ax,
    ticks=[0, 1],
    fraction=0.04,
    pad=0.02,
)
colorbar.solids.set_alpha(utility_alpha)
colorbar.ax.set_yticklabels(["low", "high"])
colorbar.set_label("Utility", labelpad=-8)
colorbar.outline.set_visible(False)
ax_curve.set_title("Learning curve of this run", loc="left")
ax_curve.set_xlabel("Acquired labels")
ax_curve.set_ylabel("Test accuracy")
ax_curve.xaxis.set_major_locator(MaxNLocator(integer=True))
ax_curve.grid(axis="y", color="#e3e5e8")
ax_curve.margins(x=0.03)
ax_curve.set_ylim(0.3, 1.02)
artists = []
n_acquired, accuracies = [], []

# The active learning cycle:
n_cycles = 20
batch_size = 1
for c in range(n_cycles):
    # Fit and evaluate the classifier.
    clf.fit(X, y)
    is_lbld = is_labeled(y, missing_label=MISSING_LABEL)
    n_acquired.append(np.sum(is_lbld))
    accuracies.append(clf.score(X_test, y_test))

    # Query the next sample(s).
    if not switching_point:
        # DWUS
        query_idx, utils = qs.query(
            X=X,
            y=y,
            clf=clf,
            utility_weight=density,
            batch_size=batch_size,
            return_utilities=True,
        )
        utilities = utils[0]
        switching_point = utilities[query_idx[0]] - u_max < delta
        u_max = utilities[query_idx[0]]
        strategy = "DWUS"
    else:
        # DWUS + US
        utils_US = qs.query(
            X=X, y=y, clf=clf, batch_size=batch_size, return_utilities=True
        )[1][0]
        err = np.nanmean(utils_US)
        utilities = (1 - err) * utils_US + err * density
        query_idx = simple_batch(
            utilities, random_state, batch_size=batch_size
        )
        strategy = "DWUS + US"

    # Capture the current plot state.
    coll_old = list(ax.collections)

    # Update plot with utility values, decision boundary, and samples.
    plot_contour_for_samples(
        X,
        utilities,
        feature_bound=feature_bound,
        res=31,
        ax=ax,
        replace_nan=None,
        contour_dict={"cmap": utility_cmap, "alpha": utility_alpha},
    )
    plot_decision_boundary(
        clf,
        feature_bound,
        ax=ax,
        cmap=class_cmap,
        boundary_dict={"colors": line_color},
    )
    ax.scatter(
        X[~is_lbld, 0],
        X[~is_lbld, 1],
        s=16,
        facecolors="none",
        edgecolors=class_cmap(y_pool[~is_lbld]),
        zorder=2,
    )
    ax.scatter(
        X[is_lbld, 0],
        X[is_lbld, 1],
        s=46,
        facecolors=class_cmap(y_pool[is_lbld]),
        edgecolors=line_color,
        zorder=3,
    )
    ax.scatter(
        X[query_idx, 0],
        X[query_idx, 1],
        s=320,
        facecolors=(selection_color, 0.28),
        edgecolors=selection_color,
        linewidths=2.2,
        zorder=4,
    )
    title = ax.text(
        0,
        1.03,
        f"Cycle {c + 1}: {n_acquired[-1]} labels acquired, {strategy}",
        size=plt.rcParams["axes.titlesize"],
        transform=ax.transAxes,
    )

    # Update the learning curve.
    (curve,) = ax_curve.plot(n_acquired, accuracies, c=line_color, lw=2)
    point = ax_curve.scatter(n_acquired[-1], accuracies[-1], c=line_color)
    value = ax_curve.annotate(
        f"{accuracies[-1]:.2f}",
        (n_acquired[-1], accuracies[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
    )

    coll_new = [x for x in ax.collections if x not in coll_old]
    artists.append(coll_new + [title, curve, point, value])

    # Label the queried samples.
    y[query_idx] = y_pool[query_idx]

ani = animation.ArtistAnimation(fig, artists, interval=1000)

# sphinx_gallery_defer_figures

# %%
# .. raw:: html
#
#    <div class="visualization-legend">
#    <p class="visualization-legend-title kicker">Legend</p>
#    <ul class="visualization-legend-items">
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PGNpcmNsZSBjeD0iMTYiIGN5PSIxMCIgcj0iMyIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjMmE3OGQ2Ii8+PC9zdmc+" width="32" height="20" alt="">Unlabeled sample of class 0</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PGNpcmNsZSBjeD0iMTYiIGN5PSIxMCIgcj0iMyIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjMWJhZjdhIi8+PC9zdmc+" width="32" height="20" alt="">Unlabeled sample of class 1</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PGNpcmNsZSBjeD0iMTYiIGN5PSIxMCIgcj0iNC41IiBmaWxsPSIjMmE3OGQ2IiBzdHJva2U9IiMyMjI4MzIiLz48L3N2Zz4=" width="32" height="20" alt="">Labeled sample of class 0</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PGNpcmNsZSBjeD0iMTYiIGN5PSIxMCIgcj0iNC41IiBmaWxsPSIjMWJhZjdhIiBzdHJva2U9IiMyMjI4MzIiLz48L3N2Zz4=" width="32" height="20" alt="">Labeled sample of class 1</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PGNpcmNsZSBjeD0iMTYiIGN5PSIxMCIgcj0iNyIgZmlsbD0iI2ViNjgzNCIgZmlsbC1vcGFjaXR5PSIwLjI4IiBzdHJva2U9IiNlYjY4MzQiIHN0cm9rZS13aWR0aD0iMiIvPjwvc3ZnPg==" width="32" height="20" alt="">Sample selected in this cycle</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PHBhdGggZD0iTTUgMTAgSDI3IiBzdHJva2U9IiMyMjI4MzIiIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLW9wYWNpdHk9IjEiLz48L3N2Zz4=" width="32" height="20" alt="">Decision boundary</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PHBhdGggZD0iTTUgMTAgSDI3IiBzdHJva2U9IiMyYTc4ZDYiIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLW9wYWNpdHk9IjEiIHN0cm9rZS1kYXNoYXJyYXk9IjQgMyIvPjwvc3ZnPg==" width="32" height="20" alt="">75% confidence for class 0</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PHBhdGggZD0iTTUgMTAgSDI3IiBzdHJva2U9IiMxYmFmN2EiIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLW9wYWNpdHk9IjEiIHN0cm9rZS1kYXNoYXJyYXk9IjQgMyIvPjwvc3ZnPg==" width="32" height="20" alt="">75% confidence for class 1</li>
#    <li><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIyMCIgdmlld0JveD0iMCAwIDMyIDIwIj48cmVjdCB4PSIwLjUiIHk9IjAuNSIgd2lkdGg9IjMxIiBoZWlnaHQ9IjE5IiByeD0iMyIgZmlsbD0iI2ZmZmZmZiIgc3Ryb2tlPSIjZDFkNWRhIi8+PHJlY3QgeD0iNCIgeT0iNSIgd2lkdGg9IjQuOCIgaGVpZ2h0PSIxMCIgZmlsbD0iI2ZjZmJmZCIgZmlsbC1vcGFjaXR5PSIwLjM1Ii8+PHJlY3QgeD0iOC44IiB5PSI1IiB3aWR0aD0iNC44IiBoZWlnaHQ9IjEwIiBmaWxsPSIjZGFkYWViIiBmaWxsLW9wYWNpdHk9IjAuMzUiLz48cmVjdCB4PSIxMy42IiB5PSI1IiB3aWR0aD0iNC44IiBoZWlnaHQ9IjEwIiBmaWxsPSIjOWU5YWM4IiBmaWxsLW9wYWNpdHk9IjAuMzUiLz48cmVjdCB4PSIxOC40IiB5PSI1IiB3aWR0aD0iNC44IiBoZWlnaHQ9IjEwIiBmaWxsPSIjNjk1MGEzIiBmaWxsLW9wYWNpdHk9IjAuMzUiLz48cmVjdCB4PSIyMy4yIiB5PSI1IiB3aWR0aD0iNC44IiBoZWlnaHQ9IjEwIiBmaWxsPSIjM2YwMDdkIiBmaWxsLW9wYWNpdHk9IjAuMzUiLz48L3N2Zz4=" width="32" height="20" alt="">Utility, from low to high</li>
#    </ul>
#    <p class="visualization-legend-note">The learning curve shows a single run on a small synthetic dataset. Runs with other data or seeds can give noticeably different curves.</p>
#    </div>

# %%
plt.show()

# %%
# .. rubric:: References:
#
# The implementation of this strategy is based on :footcite:t:`donmez2007dual`.
#
# .. footbibliography::
