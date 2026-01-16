from sentence_transformers import SentenceTransformer
import faiss, pickle, numpy as np

index = faiss.read_index("data/index/index.faiss")
with open("data/index/meta.pkl", "rb") as f:
    meta = pickle.load(f)

model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

query = "What is NAV in mutual funds?"
q_vec = model.encode([query], normalize_embeddings=True)
D, I = index.search(np.array(q_vec, dtype=np.float32), 3)

print("Top retrieved chunks:\n")
for i in I[0]:
    print(meta["texts"][i][:250], "\n---\n")
