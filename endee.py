import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class Endee:
    def __init__(self, name=None):
        self.name = name
        self.documents = []
        self.embeddings = []

    def insert(self, ids=None, documents=None, embeddings=None):
        if documents is None or embeddings is None:
            return

        for doc, emb in zip(documents, embeddings):
            self.documents.append(doc)
            self.embeddings.append(emb)

    def search(self, query_embedding, n_results=3):
        if len(self.embeddings) == 0:
            return []

        similarities = cosine_similarity(
            [query_embedding],
            self.embeddings
        )[0]

        top_indices = np.argsort(similarities)[::-1][:n_results]

        results = []
        for i in top_indices:
            results.append({
                "text": self.documents[i],
                "score": similarities[i]
            })

        return results
