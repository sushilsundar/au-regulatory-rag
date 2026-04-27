from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load the free local embedding model (downloads ~130MB first run, cached after)
print("Loading embedding model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# Three sample AU regulatory sentences
sentences = [
    "APRA requires banks to maintain adequate capital buffers under CPS 234.",
    "Capital adequacy standards ensure financial institutions remain solvent during stress.",
    "The Reserve Bank of Australia sets the official cash rate.",
]

print("Embedding sentences...")
embeddings = model.encode(sentences)

# Compute cosine similarity between all pairs
sim_matrix = cosine_similarity(embeddings)

print("\n--- Similarity Results ---")
labels = ["APRA capital (A)", "Capital adequacy (B)", "RBA cash rate (C)"]
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = sim_matrix[i][j]
        print(f"  {labels[i]}  <->  {labels[j]}:  {score:.3f}")

print("\nExpected: A<->B high (same topic), A<->C and B<->C lower.")