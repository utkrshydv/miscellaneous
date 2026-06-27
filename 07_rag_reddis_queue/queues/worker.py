from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI
import os


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

#Vector Embedding
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

#load from db
vector_db = QdrantVectorStore.from_existing_collection(
  url="http://localhost:6333",
  collection_name="learning_rag",
  embedding=embedding_model
)

def process_query(query:str):
  print("Searching Chunks", query)
  search_results = vector_db.similarity_search(query=query)

  context = "\n\n\n".join([
    f"Page Content: {result.page_content}\n"
    f"Page Number: {result.metadata['page_label']}\n"
    f"File Location: {result.metadata['source']}"
    for result in search_results
  ])

  SYSTEM_PROMPT = f"""
  You are a helpful AI Assistant who answers user query based on the available context retrieved from a PDF file along with page_contents and page number.

  You should on;y answer the user based on the following context and navigate the user to open the right page number to know more.

  Context:
  {context}
  """

  response = client.chat.completions.create(
  model="llama-3.1-8b-instant",
  messages=[
    { "role": "system", "content": SYSTEM_PROMPT },
    { "role": "user", "content": query }
    ]
  )

  print(f"🤖: {response.choices[0].message.content}")

  return response.choices[0].message.content