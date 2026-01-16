# src/retriever.py
import pickle
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Embedding model (same as used for indexing)
EMB_MODEL = "sentence-transformers/all-mpnet-base-v2"


def load_index(index_path, meta_path):
    """Load FAISS index and corresponding metadata"""
    print("📦 Loading FAISS index and metadata...")
    index = faiss.read_index(str(index_path))
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta

def retrieve(query, index, meta, model, top_k=4):
    """Retrieve top-k most similar text chunks"""
    query_vec = model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(query_vec, dtype=np.float32), top_k)

    results = []
    for rank, idx in enumerate(I[0]):
        results.append({
            "rank": rank + 1,
            "text": meta["texts"][idx],
            "source": meta["sources"][idx],
            "score": float(D[0][rank])
        })
    return results

def evaluate(test_data, index, meta, model, top_k=5):
    """Evaluate retriever accuracy and error rate"""
    correct = 0
    total = len(test_data)

    for _, row in tqdm(test_data.iterrows(), total=total):
        q = row["question"]
        expected = row["expected_keyword"].lower()  # a keyword to match in retrieved chunk
        results = retrieve(q, index, meta, model, top_k)
        # Check if expected keyword appears in any of top-k retrieved chunks
        found = any(expected in r["text"].lower() for r in results)
        if found:
            correct += 1

    accuracy = correct / total
    error_rate = 1 - accuracy
    print("\n📊 Evaluation Results:")
    print(f"Total Queries: {total}")
    print(f"Correct Retrievals: {correct}")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Error Rate: {error_rate*100:.2f}%")

if __name__ == "__main__":
    index_path = "data/index/index.faiss"
    meta_path = "data/index/meta.pkl"

    model = SentenceTransformer(EMB_MODEL)
    index, meta = load_index(index_path, meta_path)

    # Interactive Query Mode
    print("\n💬 Type 'test' to run evaluation or ask a question directly.")
    while True:
        query = input("\nEnter your query (or 'exit' to quit): ").strip()
        if query.lower() == "exit":
            break
        elif query.lower() == "test":
            # Example test dataset
            test_data = pd.DataFrame([
                {"question": "What is NAV in mutual funds?", "expected_keyword": "net asset value"},
                {"question": "Explain SIP.", "expected_keyword": "systematic investment plan"},
                {"question": "What are equity funds?", "expected_keyword": "equity"},
                {"question": "Define debt funds.", "expected_keyword": "debt"},
                {"question": "What is a mutual fund?", "expected_keyword": "mutual fund"},
            ])
            evaluate(test_data, index, meta, model)
        else:
            results = retrieve(query, index, meta, model,top_k=10)
            print("\n🎯 Top retrieved chunks:")
            for r in results:
                print(f"\nRank {r['rank']} | Score: {r['score']:.3f}")
                print(f"Text: {r['text'][:300]}...")
                print(f"Source: {r['source']}")
