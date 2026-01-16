import pickle
import os
import numpy as np

# Path to your meta.pkl
META_PATH = "data/index/meta.pkl"

# Load metadata
with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

# Basic stats
num_chunks = len(meta["texts"])
print(f"\n📊 Total chunks: {num_chunks}")

# Example preview
print("\n🔹 Example text snippet:")
print(meta["texts"][0][:300])
print(f"Source: {meta['sources'][0]}")

# Compute average chunk length
lengths = [len(t.split()) for t in meta["texts"]]
avg_len = np.mean(lengths)
print(f"\n🧾 Average chunk length: {avg_len:.1f} words")

# Size of original file (for reference)
file_size = os.path.getsize(META_PATH) / (1024 * 1024)
print(f"💾 meta.pkl size: {file_size:.2f} MB")

# Interpret dataset scale
if num_chunks < 1000:
    scale = "🟢 SMALL dataset – perfect for local CPU testing"
elif num_chunks < 10000:
    scale = "🟡 MEDIUM dataset – still fine on CPU"
else:
    scale = "🔴 LARGE dataset – consider FAISS GPU for speed"

print(f"\n📈 Dataset scale: {scale}\n")
