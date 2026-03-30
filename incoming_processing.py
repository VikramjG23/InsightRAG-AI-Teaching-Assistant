import requests
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    embedding = r.json()["embeddings"] 
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3   # 🔥 more accurate answers
        }
    })
    return r.json()["response"]


Query_embedding = os.listdir("embedding_df") #List all the pkl files in embedding_df folder

for pkl_file in Query_embedding:
    df = joblib.load(f"embedding_df/{pkl_file}")
# df = joblib.load(f"embedding_df/{Query_embedding[0]}")

#Taking user query and creating embedding for it
incoming_query = input("Enter your query: ")
question_embedding = create_embedding([incoming_query])[0]
# print("Question Embedding:", question_embedding)

#finding similarity between question embedding and chunk embeddings
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape) #By doing vstack we are converting list of lists into 2D array

similarity = cosine_similarity( np.vstack(df['embedding'].values),[question_embedding]).flatten() #flatten is used to convert 2D array into 1D array
# print("Similarity Scores:", similarity)
Top_result = 10
max_index = similarity.argsort()[::-1][0:Top_result] #argsort returns the indices that would sort the array, [::-1] is used to reverse the order, [0:Top_result] is used to get the top results
# print(max_index)

new_df = df.loc[max_index] # loc is used to select rows and columns by label, we are selecting the rows with max_index and columns with max_index+1, max_index+2, max_index+3 which are title, start and text respectively
print("Top Results:", similarity[max_index])
# print(new_df[["title","start","text"]])

prompt = f'''
You are a highly intelligent Data Analytics teaching assistant.

The student is learning from the "5 Minutes Engineering" course.

Below are the most relevant video subtitle chunks retrieved based on the user's question.

Each chunk contains:
- Video title
- Start time (in seconds)
- End time (in seconds)
- Spoken text

Video Data:
{new_df[["title","start","end","text"]].to_json(orient="records")}

User Question:
"{incoming_query}"

Instructions:

1. Carefully analyze ALL provided chunks and identify where the topic is ACTUALLY explained (not just mentioned).
2. Ignore chunks where the topic is only briefly mentioned without explanation.
3. Combine multiple chunks if needed to form a meaningful answer.
4. Provide a clear explanation using the available context.
5. Convert timestamps into minutes:seconds format.
6. If the content is insufficient, clearly say that the explanation is limited in the video.

Output Format:

 Video: <video title>

 Time: <start - end>(in minutes:seconds)

 Explanation: <clear and meaningful explanation>

 Guidance: Watch this section for understanding the concept.

IMPORTANT:
- Do NOT include chunks where the topic is only mentioned without explanation.
- Do NOT ask follow-up questions.
- Do NOT hallucinate beyond given content.
- If not found, say: "This topic is not properly covered in the provided video content."
'''
with open("prompt.txt","w") as f:
    f.write(prompt)
# for index,item in new_df.iterrows():
#     print(index,item["title"],item["start"],item["end"],item["text"])

response = inference(prompt)
print(response)

with open("response.txt","w") as f:
    f.write(response)