---
title: rag_project
app_file: app.py
sdk: gradio
sdk_version: 5.42.0
---


# Multi-Language RAG System

## Problem Statement
The goal of this project is to build a **RAG (Retrieval-Augmented Generation) system** that can retrieve information from documents in multiple languages and provide answers in the user's preferred language. The system also handles translation and preserves cultural context appropriately.

---

## Key Features
- Multi-language document processing and indexing
- Cross-language information retrieval
- Translation accuracy and cultural context preservation
- User preference-based response language
- Language detection and routing
- Context-aware response generation
- Simple and intuitive Gradio-based interface

---

## Technical Challenges
- Cross-lingual embedding alignment
- Maintaining translation quality
- Preserving cultural context
- Language-specific tokenization
- Multi-script text processing

---

## Project Scope
This RAG system focuses on **text-based documents** and supports multiple languages.  
The system uses:
- **Embedding models:** HuggingFace Sentence Transformers  
- **Vector database:** Chroma  
- **Chunking strategy:** Custom, based on document structure  
- **Generation:** Context-aware retrieval using Gradio app  

---

## Setup Instructions (Local)
1. Clone the repository:

```bash
git clone https://github.com/Palakmalik1594/multi-language-rag-system.git
cd multi-language-rag-system

2.Create and activate virtual environment:
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate


3. Install dependencies
pip install -r requirements.txt

###PLEASE GENERATE A TOKEN FROM HUGGINGFACE IF USING LOCALLY####
4. Run the Gradio app:
python app.py


5. The app will give a temporary public URL, for example:

(.venv) (base) PS D:\multilang-rag> python app.py
Device set to use cpu
* Running on local URL:  http://127.0.0.1:7860
* Running on public URL: https://4a1c6240df98fb018f.gradio.live

############Live Demo#########################
Temporary Gradio share link (valid for 1 week):
 Running on public URL: https://4a1c6240df98fb018f.gradio.live
 Running on local URL:  http://127.0.0.1:7860


Evaluation
Retrieval accuracy: Tested with multiple languages, correct answers returned for Hindi, English, and Spanish queries.
Latency: Low, dependent on local CPU.
Notes: The system handles multi-language documents with translation and cultural context preservation.

######STRUCTURE#####
![structure of folder](images/structure.png)

Output:
![Output site](images/Output.png)

###How to Contribute#####
Fork this repository
Add new documents in data/ folder
Update embeddings using eval_basic.py
Run app.py to test



####References########
HuggingFace Sentence Transformers
Chroma Vector Database
Gradio Documentation