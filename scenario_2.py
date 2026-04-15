# =============================================================================
# Gaussian Mixture Model (GMM) Clustering – Mall Customer Segmentation
# Dataset: Mall_Customers.csv
# =============================================================================

# ── 1. Import Libraries ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ── 2. Load Dataset ──────────────────────────────────────────────────────────
df = pd.read_csv("Mall_Customers.csv")

print("=" * 65)
print("DATASET OVERVIEW")
print("=" * 65)
print(f"Shape : {df.shape}")
print(df.head())
print("\nMissing values:\n", df.isnull().sum())

# ── 3. Preprocessing & Scaling ───────────────────────────────────────────────
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X_raw = df[features].values

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

print("\n✅ Features scaled using StandardScaler")
print(f"   Feature means after scaling : {X.mean(axis=0).round(6)}")
print(f"   Feature stds  after scaling : {X.std(axis=0).round(6)}")

# ── 4. Choose Number of Components via AIC / BIC ─────────────────────────────
print("\n" + "=" * 65)
print("MODEL SELECTION – AIC / BIC / Log-Likelihood / Silhouette")
print("=" * 65)

K_range = range(2, 11)
aics, bics, log_likelihoods, sil_scores = [], [], [], []

for k in K_range:
    gmm = GaussianMixture(n_components=k, covariance_type="full",
                          n_init=5, random_state=42)
    gmm.fit(X)
    aics.append(gmm.aic(X))
    bics.append(gmm.bic(X))
    log_likelihoods.append(gmm.score(X) * len(X))   # total log-likelihood
    labels = gmm.predict(X)
    sil_scores.append(silhouette_score(X, labels))

print(f"{'K':>4}  {'AIC':>10}  {'BIC':>10}  {'LogLik':>12}  {'Silhouette':>12}")
print("-" * 55)
for k, a, b, ll, s in zip(K_range, aics, bics, log_likelihoods, sil_scores):
    print(f"{k:>4}  {a:>10.2f}  {b:>10.2f}  {ll:>12.2f}  {s:>12.4f}")

best_k_bic = list(K_range)[np.argmin(bics)]
best_k_aic = list(K_range)[np.argmin(aics)]
best_k_sil = list(K_range)[np.argmax(sil_scores)]
optimal_k  = best_k_bic          # BIC preferred for model selection

print(f"\n→ Best K by BIC        : {best_k_bic}")
print(f"→ Best K by AIC        : {best_k_aic}")
print(f"→ Best K by Silhouette : {best_k_sil}")
print(f"→ Using K = {optimal_k}  (BIC criterion)\n")

# ── 5. Fit Final GMM (Expectation-Maximization) ───────────────────────────────
gmm_final = GaussianMixture(n_components=optimal_k, covariance_type="full",
                             n_init=10, random_state=42)
gmm_final.fit(X)

print("=" * 65)
print(f"GMM FITTED  (K={optimal_k}, covariance_type='full')")
print("=" * 65)
print(f"Converged          : {gmm_final.converged_}")
print(f"EM iterations      : {gmm_final.n_iter_}")
print(f"Log-Likelihood     : {gmm_final.score(X) * len(X):.4f}")
print(f"AIC                : {gmm_final.aic(X):.4f}")
print(f"BIC                : {gmm_final.bic(X):.4f}")

# Learned component parameters (in original scale for interpretability)
means_orig   = scaler.inverse_transform(gmm_final.means_)
weights      = gmm_final.weights_

print("\nLearned Component Parameters (original scale):")
print(f"{'Comp':>5}  {'Weight':>8}  {'Mean Income':>13}  {'Mean Spending':>15}")
print("-" * 48)
for i, (w, m) in enumerate(zip(weights, means_orig)):
    print(f"{i:>5}  {w:>8.4f}  {m[0]:>13.2f}  {m[1]:>15.2f}")

# ── 6. Predict Cluster Probabilities (Soft Assignment) ───────────────────────
proba = gmm_final.predict_proba(X)          # shape: (200, K)

print("\n" + "=" * 65)
print("SOFT CLUSTER MEMBERSHIP – first 8 samples")
print("=" * 65)
header = "  ".join([f"P(C{i})" for i in range(optimal_k)])
print(f"{'Sample':>7}  {header}")
print("-" * (10 + 9 * optimal_k))
for idx in range(8):
    probs = "  ".join([f"{p:.4f}" for p in proba[idx]])
    print(f"{idx:>7}  {probs}")

# Entropy of membership (higher = more uncertain)
entropy = -np.sum(proba * np.log(proba + 1e-9), axis=1)
print(f"\nMembership entropy  – mean: {entropy.mean():.4f}  "
      f"(0 = certain, ln(K)={np.log(optimal_k):.4f} = maximum uncertainty)")

# ── 7. Hard Cluster Assignment ────────────────────────────────────────────────
df["GMM_Cluster"] = gmm_final.predict(X)
df["GMM_MaxProb"] = proba.max(axis=1)

print("\n" + "=" * 65)
print("HARD CLUSTER ASSIGNMENT")
print("=" * 65)
print(f"Silhouette Score   : {silhouette_score(X, df['GMM_Cluster']):.4f}")
print(f"Samples per cluster: {dict(df['GMM_Cluster'].value_counts().sort_index())}")

# Cluster characteristics
cluster_summary = df.groupby("GMM_Cluster")[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)", "GMM_MaxProb"]
].mean().round(2)
cluster_summary.columns = ["Avg Age", "Avg Income", "Avg Spending", "Avg Max Prob"]
print("\nCluster characteristics:")
print(cluster_summary)

# ── 8. Compare GMM vs K-Means ────────────────────────────────────────────────
km = KMeans(n_clusters=optimal_k, init="k-means++", n_init=10, random_state=42)
km.fit(X)
df["KMeans_Cluster"] = km.labels_

gmm_sil = silhouette_score(X, df["GMM_Cluster"])
km_sil  = silhouette_score(X, df["KMeans_Cluster"])

print("\n" + "=" * 65)
print("GMM vs K-MEANS COMPARISON")
print("=" * 65)
print(f"{'Metric':<30} {'GMM':>10} {'K-Means':>10}")
print("-" * 52)
print(f"{'Silhouette Score':<30} {gmm_sil:>10.4f} {km_sil:>10.4f}")
print(f"{'Log-Likelihood':<30} {gmm_final.score(X)*len(X):>10.2f} {'N/A':>10}")
print(f"{'AIC':<30} {gmm_final.aic(X):>10.2f} {'N/A':>10}")
print(f"{'BIC':<30} {gmm_final.bic(X):>10.2f} {'N/A':>10}")
print(f"{'Inertia (WCSS)':<30} {'N/A':>10} {km.inertia_:>10.2f}")
print(f"{'Soft assignments?':<30} {'Yes':>10} {'No':>10}")
print(f"{'Cluster shape':<30} {'Elliptical':>10} {'Spherical':>10}")

# Agreement between GMM and KMeans
agree = (df["GMM_Cluster"] == df["KMeans_Cluster"]).mean()
print(f"\nLabel agreement (raw, before permutation) : {agree:.2%}")

# ── 9. Helper – draw covariance ellipse ──────────────────────────────────────
def draw_ellipse(ax, mean, cov, color, alpha=0.20, n_std=2.0):
    """Draw a covariance ellipse for a 2-D Gaussian component."""
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(vals)
    ell = Ellipse(xy=mean, width=w, height=h, angle=theta,
                  color=color, alpha=alpha, lw=2, edgecolor=color,
                  facecolor=color)
    ax.add_patch(ell)

# ── 10. Visualizations ───────────────────────────────────────────────────────
colors = cm.tab10(np.linspace(0, 1, optimal_k))

fig = plt.figure(figsize=(18, 14))
fig.suptitle("GMM Clustering – Mall Customer Segmentation", fontsize=16, fontweight="bold")

gs = fig.add_gridspec(3, 3, hspace=0.40, wspace=0.35)

# ─ Plot 1: AIC & BIC vs K ─────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(list(K_range), aics, "b^--", label="AIC", linewidth=2, markersize=7)
ax1.plot(list(K_range), bics, "rs-",  label="BIC", linewidth=2, markersize=7)
ax1.axvline(optimal_k, color="green", linestyle=":", linewidth=1.5,
            label=f"Best K={optimal_k}")
ax1.set_xlabel("K (components)")
ax1.set_ylabel("Score")
ax1.set_title("AIC & BIC vs K")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# ─ Plot 2: Silhouette Score vs K ──────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(list(K_range), sil_scores, "go-", linewidth=2, markersize=7)
ax2.axvline(best_k_sil, color="red", linestyle="--", linewidth=1.5,
            label=f"Best K={best_k_sil}")
ax2.set_xlabel("K (components)")
ax2.set_ylabel("Silhouette Score")
ax2.set_title("Silhouette Score vs K (GMM)")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# ─ Plot 3: Log-Likelihood vs K ────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(list(K_range), log_likelihoods, "m*-", linewidth=2, markersize=9)
ax3.set_xlabel("K (components)")
ax3.set_ylabel("Total Log-Likelihood")
ax3.set_title("Log-Likelihood vs K (GMM)")
ax3.grid(True, alpha=0.3)

# ─ Plot 4: GMM Hard Clusters + Ellipses ──────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0:2])
for i in range(optimal_k):
    mask = df["GMM_Cluster"] == i
    ax4.scatter(
        df.loc[mask, "Annual Income (k$)"],
        df.loc[mask, "Spending Score (1-100)"],
        color=colors[i], label=f"Cluster {i}",
        s=70, alpha=0.8, edgecolors="white", linewidth=0.5,
    )
    # Draw ellipse in original space
    mean_s = gmm_final.means_[i]
    cov_s  = gmm_final.covariances_[i]
    mean_o = scaler.inverse_transform(mean_s.reshape(1, -1))[0]
    # Scale covariance back (cov_orig ≈ S^T * cov_scaled * S where S=std)
    S = scaler.scale_
    cov_o = cov_s * np.outer(S, S)
    draw_ellipse(ax4, mean_o, cov_o, colors[i], alpha=0.15)
    ax4.scatter(*mean_o, s=220, color=colors[i], marker="X",
                edgecolors="black", linewidth=1.2, zorder=5)

ax4.set_xlabel("Annual Income (k$)", fontsize=11)
ax4.set_ylabel("Spending Score (1-100)", fontsize=11)
ax4.set_title(f"GMM Clusters (K={optimal_k}) with Covariance Ellipses", fontsize=12)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

# ─ Plot 5: Soft Probability Heatmap (top-2 components) ───────────────────
ax5 = fig.add_subplot(gs[1, 2])
# Show max-probability for each point (certainty map)
sc = ax5.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["GMM_MaxProb"], cmap="RdYlGn", s=60,
    vmin=0.5, vmax=1.0, edgecolors="grey", linewidth=0.3
)
plt.colorbar(sc, ax=ax5, label="P(best cluster)")
ax5.set_xlabel("Annual Income (k$)", fontsize=11)
ax5.set_ylabel("Spending Score (1-100)", fontsize=11)
ax5.set_title("Cluster Membership Certainty\n(green=certain, red=uncertain)", fontsize=11)
ax5.grid(True, alpha=0.3)

# ─ Plot 6: GMM Contour Plot (probability density) ─────────────────────────
ax6 = fig.add_subplot(gs[2, 0:2])
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))
grid = np.c_[xx.ravel(), yy.ravel()]
log_prob = gmm_final.score_samples(grid).reshape(xx.shape)
cf = ax6.contourf(xx, yy, np.exp(log_prob), levels=20,
                  cmap="Blues", alpha=0.7)
plt.colorbar(cf, ax=ax6, label="Probability Density")
for i in range(optimal_k):
    mask = df["GMM_Cluster"] == i
    ax6.scatter(X[mask, 0], X[mask, 1], color=colors[i],
                s=40, alpha=0.9, edgecolors="white", linewidth=0.3,
                label=f"Cluster {i}")
ax6.scatter(gmm_final.means_[:, 0], gmm_final.means_[:, 1],
            s=200, c="red", marker="X", zorder=6, label="Means")
ax6.set_xlabel("Annual Income (scaled)", fontsize=11)
ax6.set_ylabel("Spending Score (scaled)", fontsize=11)
ax6.set_title("GMM Contour Plot – Probability Density (scaled space)", fontsize=12)
ax6.legend(fontsize=9)

# ─ Plot 7: GMM vs K-Means Side-by-Side ────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
# Map cluster labels to a common color by component weight rank
km_centers = scaler.inverse_transform(km.cluster_centers_)
for i in range(optimal_k):
    mask = df["KMeans_Cluster"] == i
    ax7.scatter(
        df.loc[mask, "Annual Income (k$)"],
        df.loc[mask, "Spending Score (1-100)"],
        color=colors[i], s=40, alpha=0.6,
        marker="o", label=f"KM-{i}"
    )
ax7.scatter(km_centers[:, 0], km_centers[:, 1],
            s=200, c="black", marker="X", zorder=5, label="KM centers")
ax7.set_xlabel("Annual Income (k$)", fontsize=10)
ax7.set_ylabel("Spending Score (1-100)", fontsize=10)
ax7.set_title(f"K-Means (K={optimal_k}) for Comparison", fontsize=11)
ax7.legend(fontsize=8)
ax7.grid(True, alpha=0.3)
# ─ Plot 9: Direct Comparison (GMM vs KMeans) ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12,5))

# GMM plot
axes[0].scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["GMM_Cluster"], cmap="tab10", s=50
)
axes[0].set_title("GMM Clustering")
axes[0].set_xlabel("Income")
axes[0].set_ylabel("Spending")

# KMeans plot
axes[1].scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["KMeans_Cluster"], cmap="tab10", s=50
)
axes[1].set_title("K-Means Clustering")
axes[1].set_xlabel("Income")
axes[1].set_ylabel("Spending")

plt.tight_layout()
plt.show()

plt.savefig("gmm_results.png", dpi=150, bbox_inches="tight")
# plt.show()
# ─ Plot 8: Cluster Probability Distribution ─────────────────────────
plt.figure(figsize=(8,5))

for i in range(optimal_k):
    plt.hist(proba[:, i], bins=20, alpha=0.5, label=f"Cluster {i}")

plt.xlabel("Probability")
plt.ylabel("Frequency")
plt.title("Cluster Probability Distribution")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print("\n✅ Plot saved as 'gmm_results.png'")

# ── 11. Probability Distribution per Component ───────────────────────────────
print("\n" + "=" * 65)
print("CLUSTER PROBABILITY DISTRIBUTION (per sample, first 10 rows)")
print("=" * 65)
prob_df = pd.DataFrame(proba, columns=[f"P(C{i})" for i in range(optimal_k)])
prob_df["Assigned"] = df["GMM_Cluster"].values
prob_df["MaxProb"]  = df["GMM_MaxProb"].values
print(prob_df.head(10).round(4).to_string())

# Ambiguous samples (max prob < 0.75 → soft boundary)
ambiguous = (df["GMM_MaxProb"] < 0.75).sum()
print(f"\nAmbiguous samples (max prob < 0.75) : {ambiguous} / {len(df)}")
print(f"  → These lie near cluster boundaries (soft clustering advantage)")

# ── 12. Final Summary ────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("FINAL EVALUATION SUMMARY")
print("=" * 65)
print(f"  Optimal K (BIC)        : {optimal_k}")
print(f"  Log-Likelihood         : {gmm_final.score(X) * len(X):.4f}")
print(f"  AIC                    : {gmm_final.aic(X):.4f}")
print(f"  BIC                    : {gmm_final.bic(X):.4f}")
print(f"  Silhouette (GMM)       : {gmm_sil:.4f}")
print(f"  Silhouette (K-Means)   : {km_sil:.4f}")
print(f"  Ambiguous samples      : {ambiguous}")
print(f"  EM converged           : {gmm_final.converged_}  ({gmm_final.n_iter_} iters)")
print("=" * 65)
print("Done.")