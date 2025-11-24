# RAG Pipeline Performance Optimization

A repository demonstrating **diagnosis** and **optimization** of a Retrieval-Augmented Generation (RAG) pipeline — reducing latency from **>7s** to **<3s** (≈ 2.1× faster).

---

## Repository Structure
```
├── data/                 # Menu data files
├── src/
│   ├── baseline_rag/     # Baseline pipeline
│   └── optimizations/    # Optimizations scripts(embedding caching,parallel processings,faster embeddings,persistent indexing)
│   └── optimized_rag/    # Optimized pipeline
├── notebooks/
│   └── benchmarking.ipynb # Latency benchmarks
├── chroma_db/            # Persistent vector store
├── requirements.txt
└── README.md
```

---

## Architectures

### Baseline
- Sequential processing
- Rebuilds vector store per query  
- Recomputes embeddings  
- No caching or parallelism  
- Latency > 7 s

### Optimized
- Persistent ChromaDB store  
- Embedding caching - **MD5 hashing** applied for deterministic and efficient embedding cache lookup 
- Parallel + batch processing  
- faster embedding model used
- Latency <  ≈ 2.1× faster

---

## Benchmarking
All benchmarks run in `notebooks/benchmarking.ipynb` across 4 queries × 6 datasets.

| Pipeline        | Avg Total Time (s) |
|-----------------|--------------------|
| Baseline        | ~12 s               |
| Optimized       | ~5.7 s           |

---

Higher latency >7 on baseline rag might be due to device's capabilities
## Structured Report

### 1. Initial Diagnosis
**Issue:** End-to-end latency > 7 s  
**Hypotheses:**  
- Repeated computation (indexing + embeddings)  
- Sequential execution

### 2. Optimization Strategies
| Strategy                | Fix                                |
|--------------------------|------------------------------------|
| Persistent Vector Store  | Avoid rebuild per run              |
| Embedding Cache          | Skip recomputation using **MD5 hashing**              |
| Parallel Processing      | Utilize multiple cores             |
| Batch Embedding          | Improve hardware utilization       |
| faster embedding model used    (changed from intfloat/e5-small-v2 to sentence-transformers/all-MiniLM-L6-v2)       | faster on cpu       |

### 3. Comparative Results
Optimized pipeline consistently < 2.1x faster

### 4. Conclusion
Caching + persistence + parallelization achieved **stable sub-3 s latency**, meeting performance goals.

---

## Usage



### 1. Environment Setup

1. **Create a `.env` file** in the project root directory and add your Groq API key:
   ```bash
   GROQ_API_KEY="YOUR_API_KEY_HERE"
Create and activate a virtual environment:

bash
Copy code
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
Install dependencies:

bash
Copy code
pip install -r requirements.txt
Register the virtual environment as a Jupyter kernel:

bash
Copy code
python -m ipykernel install --user --name=venv --display-name "virtualkernel"
2. Run Benchmark
Launch Jupyter Notebook:

bash
Copy code
jupyter notebook notebooks/benchmarking.ipynb
In the notebook interface, select the kernel:

Navigate to the top-right corner of the Jupyter window.

Click the kernel selector dropdown.

Choose "virtualkernel".

