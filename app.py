from rag_pipeline import ChromaStore, answer_question
import gradio as gr

PERSIST_DIR = "chroma_db"

store = ChromaStore(persist_directory=PERSIST_DIR).load_or_create()
vectorstore = store.vectorstore  # actual Chroma object

def rag_chat(query):
    return answer_question(query, vectorstore)

# Custom CSS for light brown background
css_code = """
body {
    background-color: #f5f5dc; /* light brown / beige */
}
"""

iface = gr.Interface(
    fn=rag_chat,
    inputs="text",
    outputs="text",
    title="Multi-language RAG",
    description="Ask questions in multiple languages!",
    css=css_code
)

if __name__ == "__main__":
    iface.launch(share=True)
