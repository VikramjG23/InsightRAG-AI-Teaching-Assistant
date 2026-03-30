import requests
import os
import json
import re

# -------- TEXT CLEANING FUNCTION -------- #

def clean_text(text):
    if not text:
        return ""

    # Remove new lines & tabs
    text = text.replace("\n", " ").replace("\t", " ")

    # Remove weird characters
    text = re.sub(r'[^\x20-\x7E]+', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Limit length (important)
    return text[:500]


# -------- EMBEDDING FUNCTION -------- #

def batch_embedding(texts):
    try:
        r = requests.post("http://localhost:11434/api/embed", json={
            "model": "bge-m3",
            "input": texts
        })
        res = r.json()

        if "embeddings" in res:
            return res["embeddings"]
        else:
            return None
    except:
        return None


# -------- MAIN SCRIPT -------- #

json_folder = "merged_jsons"
json_files = os.listdir(json_folder)

BATCH_SIZE = 20

for json_file in json_files:

    print(f"\n🚀 Smart Cleaning: {json_file}")

    file_path = os.path.join(json_folder, json_file)

    with open(file_path, encoding="utf-8") as f:
        content = json.load(f)

    chunks = content['chunks']
    cleaned_chunks = []

    for i in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[i:i+BATCH_SIZE]

        # 🔥 Clean texts BEFORE embedding
        texts = [clean_text(c['text']) for c in batch]

        embeddings = batch_embedding(texts)

        if embeddings is None:
            # fallback → check one by one
            for idx, chunk in enumerate(batch):

                fixed_text = clean_text(chunk['text'])

                single = batch_embedding([fixed_text])

                if single:
                    chunk['text'] = fixed_text   # ✅ FIXED TEXT
                    cleaned_chunks.append(chunk)
                else:
                    print(f"❌ Removed → Index {i+idx}")
        else:
            # batch success → update cleaned text
            for j, chunk in enumerate(batch):
                chunk['text'] = texts[j]   # ✅ SAVE CLEANED TEXT
                cleaned_chunks.append(chunk)

    content['chunks'] = cleaned_chunks

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=4)

    print(f"✅ Done {json_file}")
    print(f"📦 Final chunks: {len(cleaned_chunks)}")