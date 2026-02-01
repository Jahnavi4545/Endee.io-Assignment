from sentence_transformers import SentenceTransformer
from endee import Endee

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load dataset
with open("data.txt", "r") as f:
    documents = [line.strip() for line in f if line.strip()]

# Create embeddings
embeddings = model.encode(documents).tolist()

# Initialize Endee database
db = Endee("my_db")

# ✅ Correct insert (matches Endee.insert)
db.insert(
    documents=documents,
    embeddings=embeddings
)

print("✅ Data stored successfully in Endee Vector Database")

# User query
query = "What is artificial intelligence?"
query_embedding = model.encode(query).tolist()

# ✅ Correct search
results = db.search(
    query_embedding=query_embedding,
    n_results=3
)

print("\n🔍 Search Results:")
for r in results:
    print("-", r["text"], "| score:", round(r["score"], 3))
