# =============================================================================
# K-Means Clustering – Mall Customer Segmentation
# Dataset: Mall_Customers.csv (200 rows, 5 columns)
# =============================================================================

# ── 1. Import Libraries ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

# ── 2. Load Dataset ──────────────────────────────────────────────────────────
df = pd.read_csv("Mall_Customers.csv")

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(df.head())
print("\nColumn types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDescriptive statistics:")
print(df.describe())

# ── 3. Data Preprocessing ────────────────────────────────────────────────────
# Select features: Annual Income + Spending Score (primary)
# Age is included as optional 3rd feature (we'll do 2-feature and 3-feature runs)

features_2d = ["Annual Income (k$)", "Spending Score (1-100)"]
features_3d = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

X2 = df[features_2d].values
X3 = df[features_3d].values

# Scale features (important for K-Means – distance-based)
scaler2 = StandardScaler()
scaler3 = StandardScaler()

X2_scaled = scaler2.fit_transform(X2)
X3_scaled = scaler3.fit_transform(X3)

print("\n" + "=" * 60)
print("PREPROCESSING DONE – Features scaled with StandardScaler")
print("=" * 60)

# ── 4. Elbow Method – find optimal K ─────────────────────────────────────────
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X2_scaled)
    inertias.append(km.inertia_)
    silhouette_scores.append(silhouette_score(X2_scaled, km.labels_))

print("\n" + "=" * 60)
print("ELBOW METHOD RESULTS (2-Feature: Income + Spending Score)")
print("=" * 60)
print(f"{'K':>4}  {'Inertia':>12}  {'Silhouette':>12}")
print("-" * 32)
for k, iner, sil in zip(K_range, inertias, silhouette_scores):
    print(f"{k:>4}  {iner:>12.2f}  {sil:>12.4f}")

optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"\n→ Optimal K (highest Silhouette Score): {optimal_k}")

# ── 5. Apply K-Means with Optimal K ──────────────────────────────────────────
km_final = KMeans(n_clusters=optimal_k, init="k-means++", n_init=10, random_state=42)
km_final.fit(X2_scaled)

# ── 6. Assign Cluster Labels ──────────────────────────────────────────────────
df["Cluster"] = km_final.labels_

print("\n" + "=" * 60)
print(f"K-MEANS APPLIED  (K = {optimal_k})")
print("=" * 60)
print(f"Final Inertia       : {km_final.inertia_:.2f}")
print(f"Silhouette Score    : {silhouette_score(X2_scaled, km_final.labels_):.4f}")

# ── 7. Interpret Cluster Characteristics ─────────────────────────────────────
print("\n" + "=" * 60)
print("CLUSTER CHARACTERISTICS (mean values per cluster)")
print("=" * 60)
cluster_summary = (
    df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
    .mean()
    .round(2)
)
print(cluster_summary)

# Human-readable labels (for K=5 classic result; adapts if K differs)
def label_cluster(row):
    income, spending = row["Annual Income (k$)"], row["Spending Score (1-100)"]
    if income >= 70 and spending >= 60:
        return "💎 High Income – High Spender"
    elif income >= 70 and spending < 40:
        return "💰 High Income – Low Spender"
    elif income < 40 and spending >= 60:
        return "🛍️  Low Income – High Spender"
    elif income < 40 and spending < 40:
        return "💤 Low Income – Low Spender"
    else:
        return "📊 Average Segment"

cluster_summary["Segment Label"] = cluster_summary.apply(label_cluster, axis=1)
print("\nSegment Interpretation:")
print(cluster_summary["Segment Label"])

# ── 8. Sensitivity to Initialization (random vs k-means++) ───────────────────
print("\n" + "=" * 60)
print("SENSITIVITY TO INITIALIZATION")
print("=" * 60)
for init_method in ["random", "k-means++"]:
    runs = []
    for seed in range(10):
        km_test = KMeans(n_clusters=optimal_k, init=init_method, n_init=1, random_state=seed)
        km_test.fit(X2_scaled)
        runs.append(km_test.inertia_)
    print(f"  {init_method:12s} → Inertia: mean={np.mean(runs):.2f}, std={np.std(runs):.2f}")

# ── 9. Visualizations ────────────────────────────────────────────────────────
colors = cm.tab10(np.linspace(0, 1, optimal_k))
centroids_original = scaler2.inverse_transform(km_final.cluster_centers_)

fig, axes = plt.subplots(2, 2, figsize=(15, 11))
fig.suptitle("K-Means Clustering – Mall Customer Segmentation", fontsize=16, fontweight="bold")

# --- Plot 1: Elbow Curve ---
ax1 = axes[0, 0]
ax1.plot(list(K_range), inertias, "bo-", linewidth=2, markersize=7)
ax1.axvline(x=optimal_k, color="red", linestyle="--", label=f"Optimal K={optimal_k}")
ax1.set_xlabel("Number of Clusters (K)", fontsize=12)
ax1.set_ylabel("Inertia (WCSS)", fontsize=12)
ax1.set_title("Elbow Method – K vs Inertia", fontsize=13)
ax1.legend()
ax1.grid(True, alpha=0.4)

# --- Plot 2: Silhouette Score vs K ---
ax2 = axes[0, 1]
ax2.plot(list(K_range), silhouette_scores, "gs-", linewidth=2, markersize=7)
ax2.axvline(x=optimal_k, color="red", linestyle="--", label=f"Best K={optimal_k}")
ax2.set_xlabel("Number of Clusters (K)", fontsize=12)
ax2.set_ylabel("Silhouette Score", fontsize=12)
ax2.set_title("Silhouette Score vs K", fontsize=13)
ax2.legend()
ax2.grid(True, alpha=0.4)

# --- Plot 3: Scatter Plot of Clusters + Centroids ---
ax3 = axes[1, 0]
for i in range(optimal_k):
    mask = df["Cluster"] == i
    ax3.scatter(
        df.loc[mask, "Annual Income (k$)"],
        df.loc[mask, "Spending Score (1-100)"],
        color=colors[i],
        label=f"Cluster {i}",
        s=70, alpha=0.8, edgecolors="white", linewidth=0.5,
    )
ax3.scatter(
    centroids_original[:, 0], centroids_original[:, 1],
    s=250, c="black", marker="X", zorder=5, label="Centroids",
)
ax3.set_xlabel("Annual Income (k$)", fontsize=12)
ax3.set_ylabel("Spending Score (1-100)", fontsize=12)
ax3.set_title(f"Customer Clusters (K={optimal_k}) – Income vs Spending", fontsize=13)
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# --- Plot 4: Silhouette Plot for Optimal K ---
ax4 = axes[1, 1]
sil_vals = silhouette_samples(X2_scaled, km_final.labels_)
y_lower = 10
for i in range(optimal_k):
    cluster_sil = np.sort(sil_vals[km_final.labels_ == i])
    size = cluster_sil.shape[0]
    y_upper = y_lower + size
    ax4.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_sil,
                      facecolor=colors[i], edgecolor=colors[i], alpha=0.8)
    ax4.text(-0.05, y_lower + 0.5 * size, str(i), fontsize=9)
    y_lower = y_upper + 10

avg_sil = silhouette_score(X2_scaled, km_final.labels_)
ax4.axvline(x=avg_sil, color="red", linestyle="--",
            label=f"Avg Silhouette = {avg_sil:.3f}")
ax4.set_xlabel("Silhouette Coefficient", fontsize=12)
ax4.set_ylabel("Cluster (sorted)", fontsize=12)
ax4.set_title(f"Silhouette Plot per Cluster (K={optimal_k})", fontsize=13)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("kmeans_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Plot saved as 'kmeans_results.png'")

# ── 10. Final Metrics Summary ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL EVALUATION METRICS SUMMARY")
print("=" * 60)
print(f"  Optimal K              : {optimal_k}")
print(f"  Final Inertia (WCSS)   : {km_final.inertia_:.2f}")
print(f"  Silhouette Score       : {silhouette_score(X2_scaled, km_final.labels_):.4f}")
print(f"  Samples per Cluster    : {dict(df['Cluster'].value_counts().sort_index())}")
print("=" * 60)
print("Done.")