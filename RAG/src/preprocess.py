import os, re, json
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer

def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^A-Za-z0-9.,;:!?'\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def chunk_text(text, tokenizer, chunk_size=200, overlap=30):
    tokens = tokenizer.tokenize(text)
    chunks = []
    i = 0
    while i < len(tokens):
        chunk_tokens = tokens[i:i+chunk_size]
        chunk = tokenizer.convert_tokens_to_string(chunk_tokens)
        chunks.append(chunk.strip())
        i += chunk_size - overlap
    return chunks


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("🔍 Looking for files in:", raw_dir.resolve())
    files = list(raw_dir.glob("*.txt"))
    print("📂 Files found:", [f.name for f in files])

    if not files:
        print("⚠️ No text files found. Make sure .txt files are inside data/raw/")
        exit()

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")

    output_path = out_dir / "chunks.jsonl"
    with open(output_path, "w", encoding="utf-8") as fout:
        for file in tqdm(files, desc="Processing files"):
            text = open(file, "r", encoding="utf-8").read()
            text = clean_text(text)
            chunks = chunk_text(text, tokenizer)
            for idx, chunk in enumerate(chunks):
                record = {
                    "id": f"{file.stem}_chunk_{idx}",
                    "text": chunk,
                    "source": file.stem
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n✅ Done! Saved processed chunks to {output_path}")
