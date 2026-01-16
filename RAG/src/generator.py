import pickle
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm


#SAME EMBEDDING MODEL AS USED IN EMBED_INDEX

EMB_MODEL = "intfloat/e5-base-v2"

GEN_MODEL = "google/flan-t5-base"



def load_index(index_path, meta_path):
    """Load FAISS index and metadata"""
    print("📦 Loading FAISS index and metadata...")
    index = faiss.read_index(str(index_path))
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta


def retrieve(query, index, meta, model, top_k=3):
    """Retrieve top-k relevant text chunks"""
    query_vec = model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(query_vec, dtype=np.float32), top_k)
    context = "\n".join([meta["texts"][idx] for idx in I[0]])
    return context


def generate_answer(query, context, tokenizer, gen_model):
    """Generate answer using Flan-T5"""
    prompt = f"Answer the question based on the context below.\n\nContext: {context}\n\nQuestion: {query}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = gen_model.generate(**inputs, max_length=200)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer


def evaluate(test_data, index, meta, retriever_model, tokenizer, gen_model):
    """Evaluate accuracy and error rate using semantic similarity"""
    correct = 0
    total = len(test_data)
    results = []

    for _, row in tqdm(test_data.iterrows(), total=total):
        q = row["question"]
        expected = row["expected_answer"]

        # Step 1: Retrieve context
        context = retrieve(q, index, meta, retriever_model)

        # Step 2: Generate answer
        ans = generate_answer(q, context, tokenizer, gen_model)

        # Step 3: Compute semantic similarity
        emb_expected = retriever_model.encode(expected, convert_to_tensor=True)
        emb_generated = retriever_model.encode(ans, convert_to_tensor=True)
        similarity = float(util.cos_sim(emb_expected, emb_generated))

        # Step 4: Count as correct if similarity > threshold
        threshold = 0.7
        is_correct = similarity >= threshold
        if is_correct:
            correct += 1

        results.append({
            "question": q,
            "expected": expected,
            "generated": ans,
            "similarity": round(similarity, 3),
            "correct": is_correct
        })

    accuracy = correct / total
    error_rate = 1 - accuracy
    avg_similarity = np.mean([r["similarity"] for r in results])

    print(f"\n✅ Evaluation Results (semantic):")
    print(f"Total: {total} | Correct: {correct}")
    print(f"Accuracy: {accuracy*100:.2f}% | Error Rate: {error_rate*100:.2f}%")
    print(f"📊 Average Semantic Similarity: {avg_similarity:.3f}")

    return pd.DataFrame(results)


if __name__ == "__main__":
    index_path = "data/index/index.faiss"
    meta_path = "data/index/meta.pkl"

    print("🔹 Loading models...")
    retriever_model = SentenceTransformer(EMB_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    gen_model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)

    index, meta = load_index(index_path, meta_path)

    print("\n💬 Type 'test' to evaluate or enter a query directly.")
    while True:
        query = input("\nEnter your question (or 'exit' to quit): ").strip()
        if query.lower() == "exit":
            break
        elif query.lower() == "test":
            # 🧠 Increased test set from 5 to 10
            test_data = pd.DataFrame([
                {"question": "What is NAV in mutual funds?", "expected_answer": "Net Asset Value"},
                {"question": "Explain SIP.", "expected_answer": "Systematic Investment Plan"},
                {"question": "What are equity funds?", "expected_answer": "Funds that invest in stocks"},
                {"question": "Define debt funds.", "expected_answer": "Funds that invest in bonds or fixed income"},
                {"question": "What is a mutual fund?", "expected_answer": "A pooled investment vehicle"},
                {"question": "What are index funds?", "expected_answer": "Funds that track a market index"},
                {"question": "What is diversification in investment?", "expected_answer": "Spreading investment to reduce risk"},
                {"question": "Define asset allocation.", "expected_answer": "Distribution of investment across asset types"},
                {"question": "What is a balanced fund?", "expected_answer": "A fund that invests in both equity and debt"},
                {"question": "Explain expense ratio.", "expected_answer": "Annual fee charged by mutual funds"},
                {"question": "What is portfolio management?", "expected_answer": "managing investments to achieve specific goals"},
                {"question": "What are derivatives?", "expected_answer": "Financial contracts derived from underlying assets"},
                {"question": "What is market capitalization?", "expected_answer": "Total value of a company's shares"},
                {"question": "Define blue chip stocks.", "expected_answer": "Stocks of well-established companies"},
                {"question": "What is portfolio diversification?", "expected_answer": "Reducing risk by investing in varied assets"},
                {"question": "Explain risk management in finance.", "expected_answer": "Identifying and minimizing financial risks"},
                {"question": "What is a bond yield?", "expected_answer": "Return an investor gets on a bond"},
                {"question": "Define return on investment.", "expected_answer": "Profit earned relative to investment cost"}
            ])
            df = evaluate(test_data, index, meta, retriever_model, tokenizer, gen_model)
            df.to_csv("data/results.csv", index=False)
            print("\n📁 Saved detailed results to data/results.csv")
        else:
            context = retrieve(query, index, meta, retriever_model)
            ans = generate_answer(query, context, tokenizer, gen_model)
            print("\n🧠 Generated Answer:")
            print(ans)
