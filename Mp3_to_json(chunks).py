import whisper
import json
import os

model = whisper.load_model("small", device="cuda")

audios = os.listdir("Audios")
for audio in audios:
    # Check if the JSON file already exists
    output_file = f"jsons/{audio}.json"
    if os.path.exists(output_file):
        print(f"Skipping {audio} (already processed)")
        continue


    file_no = audio.split("_")[0]
    title= audio.split("_")[1][:-4]
    print(title)
    result = model.transcribe(audio=f"Audios/{audio}",
    # result = model.transcribe(audio=f"Audios/16_Session 16.mp3",
                              language="hi",
                              task="translate",
                              word_timestamps=False)
    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "number": file_no,
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })
    chunks_with_metadata = {
        "chunks": chunks,
        "text": result["text"]
    }

    with open(f"jsons/{audio}.json","w") as f:
        json.dump(chunks_with_metadata,f)