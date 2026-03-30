import requests
import os
import json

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


json_folder = "jsons"
json_files = os.listdir(json_folder)

BATCH_SIZE = 20

for json_file in json_files:

    print(f"\n🚀 Fast Cleaning: {json_file}")

    file_path = os.path.join(json_folder, json_file)

    with open(file_path, encoding="utf-8") as f:
        content = json.load(f)

    chunks = content['chunks']
    cleaned_chunks = []

    for i in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[i:i+BATCH_SIZE]
        texts = [c['text'] for c in batch]

        embeddings = batch_embedding(texts)

        if embeddings is None:
            # batch failed → fallback to single check
            for idx, chunk in enumerate(batch):
                print(f"⚠️ Checking individually: {i+idx}")

                single = batch_embedding([chunk['text']])

                if single:
                    cleaned_chunks.append(chunk)
                else:
                    print(f"❌ Removed → Index {i+idx}")

        else:
            # batch success → all good
            cleaned_chunks.extend(batch)

    content['chunks'] = cleaned_chunks

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=4)

    print(f"✅ Done {json_file}")
