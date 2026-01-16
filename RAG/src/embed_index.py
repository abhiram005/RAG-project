# src/embed_index.py
import json, pickle
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Model for embeddings (lightweight & domain-agnostic)
EMB_MODEL = "intfloat/e5-base-v2"





def load_chunks(path):
    texts, ids, sources = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ids.append(rec["id"])
            texts.append(rec["text"])
            sources.append(rec["source"])
    return ids, texts, sources

if __name__ == "__main__":
    data_path = Path("data/processed/chunks.jsonl")
    index_dir = Path("data/index")
    index_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("📂 Loading chunks...")
    ids, texts, sources = load_chunks(data_path)
    print(f"Loaded {len(texts)} chunks.")

    # Load embedding model
    print("🔢 Generating embeddings...")
    model = SentenceTransformer(EMB_MODEL)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)      # inner product for cosine
    index.add(embeddings)

    # Save index + metadata
    # Save index + metadata
    faiss.write_index(index, str(index_dir / "index.faiss"))
    with open(index_dir / "meta.pkl", "wb") as f:
        pickle.dump({"ids": ids, "texts": texts, "sources": sources}, f)


    print("\n✅ FAISS index built and saved to data/index/")
    print(f"Total vectors indexed: {len(ids)}")
