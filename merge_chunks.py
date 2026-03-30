import os
import json

# -------- SETTINGS -------- #
INPUT_FOLDER = "jsons"
OUTPUT_FOLDER = "merged_jsons"
MERGE_SIZE = 3   # 🔥 number of chunks to merge

# Create output folder if not exists
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def merge_chunks(chunks, merge_size):
    merged = []
    temp = []

    for i, chunk in enumerate(chunks):
        temp.append(chunk)

        # When batch full OR last chunk
        if len(temp) == merge_size or i == len(chunks) - 1:

            merged_text = " ".join([c["text"].strip() for c in temp])

            merged_chunk = {
                "number": temp[0]["number"],
                "title": temp[0]["title"],
                "start": temp[0]["start"],
                "end": temp[-1]["end"],
                "text": merged_text
            }

            merged.append(merged_chunk)
            temp = []

    return merged


# -------- MAIN SCRIPT -------- #

json_files = os.listdir(INPUT_FOLDER)

for file in json_files:

    input_path = os.path.join(INPUT_FOLDER, file)
    output_path = os.path.join(OUTPUT_FOLDER, file)

    print(f"\n🚀 Processing: {file}")

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    original_chunks = data["chunks"]

    merged_chunks = merge_chunks(original_chunks, MERGE_SIZE)

    new_data = {
        "chunks": merged_chunks,
        "text": data.get("text", "")
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(new_data, f, indent=4)

    print(f"✅ Done: {file}")
    print(f"📦 Original: {len(original_chunks)} → Merged: {len(merged_chunks)}")