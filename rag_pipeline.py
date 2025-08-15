import os
from typing import Optional
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader
import openai

from translation_module import detect_language, translate_to_english, translate_from_english

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HF_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DATA_DIR = os.getenv("DATA_DIR", "./data/sample_docs")

# -----------------------------
# Hugging Face client
# -----------------------------
_hf_client: Optional[InferenceClient] = InferenceClient(token=HF_API_TOKEN) if HF_API_TOKEN else None

# -----------------------------
# Embeddings (multilingual)
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': 'cpu'}
)

# -----------------------------
# Chroma vector store wrapper
# -----------------------------
class ChromaStore:
    def __init__(self, persist_directory=CHROMA_PATH, data_dir=DATA_DIR):
        self.persist_directory = persist_directory
        self.data_dir = data_dir
        self.vectorstore = None

    def load_or_create(self):
        if os.path.exists(self.persist_directory) and os.listdir(self.persist_directory):
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=embedding_model
            )
        else:
            os.makedirs(self.persist_directory, exist_ok=True)
            loader = DirectoryLoader(self.data_dir, glob="*.txt")
            documents = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            docs = text_splitter.split_documents(documents)

            self.vectorstore = Chroma.from_documents(
                docs,
                embedding_model,
                persist_directory=self.persist_directory
            )
        return self

# -----------------------------
# OpenAI text generation
# -----------------------------
def _openai_generate(prompt):
    openai.api_key = OPENAI_API_KEY
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=700,
    )
    return response.choices[0].message["content"]

# -----------------------------
# Hugging Face Mistral generation
# -----------------------------
def _hf_generate(prompt):
    if not _hf_client:
        return "[HF API error] HF_API_TOKEN not set"

    model_id = "mistralai/Mistral-7B-Instruct-v0.3"
    try:
        response = _hf_client.chat_completion(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=512
        )
        return response.choices[0].message["content"]
    except Exception as e:
        return f"[HF API error] {str(e)}"

def _generate(prompt: str) -> str:
    if OPENAI_API_KEY:
        return _openai_generate(prompt)
    if HF_API_TOKEN:
        return _hf_generate(prompt)
    return "No API key found. Please set OPENAI_API_KEY or HUGGINGFACEHUB_API_TOKEN."

# -----------------------------
# RAG with translation
# -----------------------------
def answer_question(query, vectorstore, k=3):
    # Detect language
    user_lang = detect_language(query)

    # Translate query to English for search
    query_en = translate_to_english(query)

    # Search in vectorstore
    docs = vectorstore.similarity_search(query_en, k=k)
    if not docs:
        return "माफ़ कीजिए, सम्बंधित जानकारी नहीं मिली। / Sorry, no matching information found."

    # Prepare context
    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = f"""
You are a helpful assistant. Use ONLY the provided context to answer.
If you don't know, say so briefly.
Answer in English.

Context:
{context}

Question (English): {query_en}

Answer:
""".strip()

    # Generate answer in English
    answer_en = _generate(prompt)

    # Translate back to user language
    final_answer = translate_from_english(answer_en, user_lang)

    return final_answer
