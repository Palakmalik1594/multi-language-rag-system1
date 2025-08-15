from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import time

embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

test_data = [
    {
        "query": "भारत की राजधानी क्या है?",
        "ground_truth": "भारत की राजधानी नई दिल्ली है।",
        "retrieved_docs": ["नई दिल्ली भारत की राजधानी है।", "भारत का सबसे बड़ा शहर मुंबई है।"],
        "generated_answer": "नई दिल्ली भारत की राजधानी है।"
    },
    {
        "query": "Capital of France?",
        "ground_truth": "The capital of France is Paris.",
        "retrieved_docs": ["Paris is the capital city of France.", "France is in Europe."],
        "generated_answer": "Paris is France's capital."
    },
    {
        "query": "¿Cuál es la capital de España?",
        "ground_truth": "La capital de España es Madrid.",
        "retrieved_docs": ["Madrid es la capital de España.", "Barcelona es una ciudad grande."],
        "generated_answer": "La capital de España es Madrid."
    }
]

retrieval_correct = 0
total_queries = len(test_data)
relevancy_scores = []
latencies = []

for item in test_data:
    start_time = time.time()

    # embeddings
    gt_emb = embedding_model.encode([item["ground_truth"]])
    ans_emb = embedding_model.encode([item["generated_answer"]])
    doc_embs = embedding_model.encode(item["retrieved_docs"])

    # retrieval accuracy
    if max(cosine_similarity(gt_emb, doc_embs)[0]) > 0.7:
        retrieval_correct += 1

    # answer relevancy
    similarity = cosine_similarity(gt_emb, ans_emb)[0][0]
    relevancy_scores.append(similarity)

    latency = time.time() - start_time
    latencies.append(latency)

retrieval_accuracy = retrieval_correct / total_queries
avg_relevancy = np.mean(relevancy_scores)
avg_latency = np.mean(latencies)

print("📊 Evaluation Results:")
print(f"Retrieval Accuracy: {retrieval_accuracy*100:.2f}%")
print(f"Average Answer Relevancy: {avg_relevancy:.2f}")
print(f"Average Latency: {avg_latency:.4f} sec")
