# How to use this RAG AI Teaching assistant on your own data
## Step 1 - Collect your videos
Move all your video files to the videos folder

## Step 2 - Convert to mp3
Convert all the video files to mp3 by ruunning video_to_mp3

## Step 3 - Convert mp3 to json 
Convert all the mp3 files to json/Chunks by ruunning mp3_to_json

## Step 4 - Delete Bad Chunks from the jsons 
Delete all the bad chunks whick creates problem for creating embeddings by ruunning Deep_Clean_Bad_Chunk.py

## Step 5 - Convert the json files to Vectors(Embeddings)
Use the file Preprocess_of_chunks.py to convert the json files to a dataframe with Embeddings and save it as a joblib pickle in embedding_df

if i want to be mearge the chunks to create mega chunks then i can use Effective Option

## Step 6 - Prompt generation and feeding to LLM

Read the joblib file and load it into the memory. Then create a relevant prompt as per the user query and feed it to the LLM By incoming_processing.py


