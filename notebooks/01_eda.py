from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/processed/heart_disease_cleaned.csv"
OUTPUT_DIR = ROOT / "evidence/eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

# 1. Target class distribution
counts = df["target"].value_counts().sort_index()
plt.figure(figsize=(7, 5))
plt.bar(["No heart disease (0)", "Heart disease (1)"], counts.values)
plt.title("Heart Disease Target Class Distribution")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_target_distribution.png", dpi=300)
plt.close()

# 2. Feature distributions
df.drop(columns="target").hist(figsize=(15, 12), bins=20, edgecolor="black")
plt.suptitle("Feature Distributions", fontsize=16)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_feature_distributions.png", dpi=300)
plt.close()

# 3. Correlation heatmap
corr = df.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(12, 9))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticklabels(corr.columns)
ax.set_title("Feature Correlation Heatmap")
fig.colorbar(im, ax=ax, label="Correlation")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "04_correlation_heatmap.png", dpi=300)
plt.close(fig)

# 4. Summary statistics
print("Dataset shape:", df.shape)
print("\nDescriptive statistics:")
print(df.describe().round(2))
print("\nTarget distribution:")
print(counts)
print("\nCorrelation with target:")
print(corr["target"].sort_values(ascending=False))

print("\nEDA charts saved in:", OUTPUT_DIR)
