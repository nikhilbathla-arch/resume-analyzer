from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy as np
import faiss

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

# Your job description knowledge base
job_descriptions = [
    "Looking for a Python backend developer with FastAPI, PostgreSQL and Docker experience.",
    "Seeking a Java Spring Boot developer with microservices and Kubernetes knowledge.",
    "Hiring a React frontend developer with TypeScript and GraphQL skills.",
    "Need a DevOps engineer with AWS, Terraform and CI/CD pipeline experience.",
    "Looking for a data scientist with Python, PyTorch and machine learning expertise."
]

def get_embedding(text, input_type="passage"):
    response = client.embeddings.create(
        model="nvidia/nv-embedqa-e5-v5",
        input=text,
        encoding_format="float",
        extra_body={"input_type": input_type}
    )
    return np.array(response.data[0].embedding, dtype="float32")

# Embed all JDs and build FAISS index
print("Building vector store...")
embeddings = np.array([get_embedding(jd, input_type="passage") for jd in job_descriptions])


index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)
print(f"Total JDs stored: {index.ntotal}")

def find_best_jd(resume_text: str) -> str:
    # Truncate to 500 tokens worth of characters (~2000 chars) before embedding
    truncated = resume_text[:2000]
    resume_embedding = get_embedding(truncated, input_type="query").reshape(1, -1)
    distances, indices = index.search(resume_embedding, k=1)
    best_match = job_descriptions[indices[0][0]]
    print(f"\nBest matching JD:\n{best_match}")
    return best_match

# Test it
sample_resume = """
Dr. Sarah Khan - Cardiologist with 10 years experience.
Skills: Patient care, Surgery, Medical diagnosis
"""

# find_best_jd(sample_resume)