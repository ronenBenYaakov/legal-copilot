import os
from dotenv import load_dotenv
from openai import OpenAI
from huggingface_hub import InferenceClient
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

HF_CLIENT = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

HF_EMBED_CLIENT = InferenceClient(
    provider="hf-inference",
    api_key=os.environ["HF_TOKEN"]
)

SERPER_API_KEY = os.environ["SERPER_API_KEY"]

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SIMILARITY_THRESHOLD = 0.75

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
google_collection = chroma_client.get_or_create_collection("google_snippets")
valid_questions_collection = chroma_client.get_or_create_collection("valid_questions_db")