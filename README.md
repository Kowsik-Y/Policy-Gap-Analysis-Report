# Policy Gap Analysis System

## Overview

This project analyzes organizational policy statements against standard NIST security rules using an offline, fully local AI pipeline. The system embeds policy clauses and NIST rules into semantic vectors using a pretrained MiniLM model from sentence-transformers and stores the NIST rule embeddings in a FAISS vector database for fast similarity search. For each policy clause, it finds the closest matching NIST rule by cosine similarity and classifies the clause as **Adequate**, **Weak**, or **Missing** based on the similarity score.

Then, using the local **Phi-2 language model** (2.7B parameters, MIT license), the system generates human-readable explanations of any compliance gaps and suggests improved policy text that better aligns with NIST guidelines. This architecture combines retrieval (vector database) with generation (LLM), implementing a **Retrieval-Augmented Generation (RAG)** pipeline that runs entirely offline after initial setup.

**Key Features:**
- ✅ **Fully Offline**: No API calls or cloud services after initial model download
- ✅ **Privacy-Preserving**: All data processing happens locally
- ✅ **Open Source**: Uses MIT-licensed Phi-2 and open models
- ✅ **Cost-Free**: No subscription fees or per-query costs
- ✅ **Semantic Understanding**: Vector embeddings capture policy meaning, not just keywords
- ✅ **Automated Suggestions**: LLM generates actionable improvement recommendations

## Architecture

### 1. Embedding & Indexing (Retrieval Component)

The system uses the **sentence-transformers** library with the `all-MiniLM-L6-v2` model to convert text into 384-dimensional semantic vectors. This embedding model is trained on semantic similarity tasks and can capture the meaning of policy statements beyond simple keyword matching.

**Process:**
1. Load NIST security rules from `data/nist_rules.txt` (one rule per line)
2. Generate embeddings for each NIST rule using MiniLM
3. Normalize embeddings to unit vectors (L2 normalization) for cosine similarity
4. Index embeddings in **FAISS** (Facebook AI Similarity Search) using `IndexFlatIP`
   - IndexFlatIP performs inner product search
   - With normalized vectors: inner product = cosine similarity
   - FAISS enables fast nearest-neighbor search in high-dimensional space

Vector databases like FAISS are fundamental to RAG systems because they allow quick retrieval of relevant information by semantic similarity rather than exact text matching. This enables the system to find related policies even when wording differs significantly.

### 2. Similarity Search & Classification

For each organizational policy clause:
1. **Embed** the clause using the same MiniLM model
2. **Search** the FAISS index to find the closest NIST rule (k=1 nearest neighbor)
3. **Compute** cosine similarity score (range: -1 to 1, higher = more similar)
4. **Classify** the gap based on similarity thresholds:
   - **Adequate** (≥ 0.8): Policy strongly aligns with NIST guideline
   - **Weak** (0.5 - 0.8): Policy partially covers the requirement, improvements needed
   - **Missing** (< 0.5): Significant compliance gap exists

These thresholds are heuristic but align with research on semantic similarity benchmarks. The classification provides a quick assessment of compliance status.

### 3. Gap Explanation & Generation (LLM Component)

**Phi-2** is a 2.7 billion parameter causal language model developed by Microsoft Research under an MIT license. It's designed to be efficient enough for local deployment while maintaining strong language understanding capabilities.

**How it works:**
1. For each policy clause, construct a prompt containing:
   - The organizational policy clause
   - The matched NIST guideline
   - Instructions to explain gaps and suggest improvements
   
2. Example prompt structure:
   ```
   You are a policy compliance analyst. Analyze the following:
   
   ORGANIZATIONAL POLICY:
   Passwords must be strong (e.g., include letters and numbers).
   
   NIST SECURITY GUIDELINE:
   All user passwords must meet complexity requirements (minimum 8 
   characters including upper-case, lower-case, numbers, and symbols).
   
   TASK:
   1. Explain any compliance gap between the policy and NIST guideline
   2. Suggest an improved policy statement that fully addresses the 
      NIST requirement
   ```

3. Feed the prompt to Phi-2 and generate text (max 256 new tokens)
4. Extract the model's analysis and improvement suggestion
5. Save results to output files

This mirrors a RAG-style pipeline where retrieved knowledge (the NIST rule from FAISS) informs the generation process. The LLM has context about both the policy and the standard, enabling it to provide specific, actionable feedback.

### 4. Offline Operation

All models are loaded from local files after initial download:
- **MiniLM model**: Cached in `~/.cache/torch/sentence_transformers/`
- **Phi-2 model**: Cached in `~/.cache/huggingface/`

No external API calls are made during inference. The system can run on an air-gapped machine after setup, making it suitable for sensitive environments where policy data cannot leave the organization's network.

## Installation

### System Requirements

- **Operating System**: macOS (10.13+), Linux, or Windows
- **RAM**: 16GB minimum (12GB may work but not recommended)
- **Disk Space**: 10GB free (6GB for models, rest for workspace)
- **Python**: 3.9 or higher
- **Internet**: Required only for initial model download (15-30 minutes)

### Setup Steps

1. **Install Python Dependencies**

   ```bash
   pip install torch>=2.0.0 transformers>=4.35.0 sentence-transformers>=2.2.0 faiss-cpu>=1.7.4 numpy>=1.24.0
   ```

   Or use the provided `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

   **Note**: This installs CPU-only versions. The system is optimized for CPU inference and does not require a GPU.

2. **Pre-Download Models (Optional but Recommended)**

   To avoid waiting during first execution, download models in advance:

   ```bash
   python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
   ```

   ```bash
   python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; \
   AutoTokenizer.from_pretrained('microsoft/phi-2', trust_remote_code=True); \
   AutoModelForCausalLM.from_pretrained('microsoft/phi-2', trust_remote_code=True)"
   ```

   This will cache models locally (~6GB total download):
   - MiniLM: ~80MB
   - Phi-2: ~5.5GB

   **First-time download may take 15-30 minutes depending on internet speed.**

3. **Verify Installation**

   ```bash
   python main.py
   ```

   If installation is correct, you'll see:
   ```
   ======================================================================
   OFFLINE POLICY GAP ANALYSIS SYSTEM
   Using: FAISS + MiniLM + Phi-2
   ======================================================================
   ```

## Usage

### Basic Usage

1. **Prepare Input Data**

   - Add NIST rules (one per line) to `data/nist_rules.txt`
   - Add your policy clauses (one per line) to `data/org_policy.txt`
   
   Example files are provided by default with sample security policies.

2. **Run Analysis**

   ```bash
   python main.py
   ```

   The script will:
   - Load and validate input files
   - Initialize embedding model (MiniLM)
   - Build FAISS index from NIST rules
   - Load Phi-2 language model
   - Analyze each policy clause
   - Generate gap reports and improvement suggestions

3. **View Results**

   - `outputs/gap_report.txt`: Detailed analysis with similarity scores and LLM explanations
   - `outputs/improved_policy.txt`: Suggested improved policy text for each clause

### Understanding Output

**gap_report.txt** contains:
- Each policy clause analyzed
- Closest matching NIST rule
- Cosine similarity score (0-1 scale)
- Classification: Adequate/Weak/Missing
- LLM-generated gap analysis and recommendations

**improved_policy.txt** contains:
- Original policy clauses
- LLM-suggested improved versions aligned with NIST requirements

### Performance Expectations

- **Embedding generation**: ~1-2 seconds for 10 rules
- **FAISS search**: < 1 second per query
- **Phi-2 generation**: ~30-60 seconds per policy clause (CPU inference)

For 10 policy clauses, expect total runtime of ~5-10 minutes after model loading.

## Project Structure

```
policy-gap-analysis/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── main.py                   # Main execution script
├── data/                     # Input data directory
│   ├── nist_rules.txt       # NIST security rules (one per line)
│   └── org_policy.txt       # Organizational policies (one per line)
└── outputs/                  # Generated analysis results
    ├── gap_report.txt       # Detailed gap analysis report
    └── improved_policy.txt  # Suggested policy improvements
```

## Troubleshooting

### Model Download Issues

**Problem**: Download times out or fails
**Solution**: 
- Check internet connection
- Try downloading models separately (see Installation step 2)
- Use a VPN if corporate firewall blocks Hugging Face

### Out of Memory Errors

**Problem**: `RuntimeError: [enforce fail at alloc_cpu.cpp]` or similar
**Solution**:
- Close other applications to free RAM
- Ensure you have 16GB+ total RAM
- On macOS, check Activity Monitor for memory pressure
- Try rebooting to clear memory leaks

**Problem**: System freezes during Phi-2 loading
**Solution**:
- This model requires 8-12GB RAM
- MacBooks with 8GB may struggle - close all other apps
- Consider upgrading RAM or using a more powerful machine

### Slow Performance

**Problem**: Analysis takes very long (>2 minutes per clause)
**Solution**:
- This is expected on older CPUs
- Phi-2 CPU inference is inherently slow (2-5 tokens/second)
- Consider processing policies in batches overnight
- M1/M2 Macs perform significantly better than Intel Macs

### Empty or Incorrect Output

**Problem**: Output files are empty or contain errors
**Solution**:
- Check that input files (`data/nist_rules.txt`, `data/org_policy.txt`) are not empty
- Verify file encoding is UTF-8
- Look for error messages in console output
- Check that `outputs/` directory has write permissions

### Import Errors

**Problem**: `ModuleNotFoundError: No module named 'sentence_transformers'`
**Solution**:
- Install dependencies: `pip install -r requirements.txt`
- Verify Python version: `python --version` (must be 3.9+)
- Use virtual environment to avoid conflicts

### FAISS Issues on macOS

**Problem**: FAISS installation fails or crashes
**Solution**:
- Ensure you're installing `faiss-cpu`, not `faiss` or `faiss-gpu`
- On M1/M2 Macs, use: `pip install faiss-cpu --no-cache-dir`
- If issues persist, try conda: `conda install -c conda-forge faiss-cpu`

## Technical Details

### Why These Models?

- **MiniLM (all-MiniLM-L6-v2)**:
  - Small size (~80MB) with strong performance
  - 384-dimensional embeddings balance quality and speed
  - Trained on 1B+ sentence pairs from diverse domains
  - Fast CPU inference (~100-200 sentences/second)

- **Phi-2**:
  - 2.7B parameters - sweet spot between capability and resource usage
  - MIT license - fully open for commercial use
  - Strong reasoning and text generation capabilities
  - Can run on consumer hardware (16GB RAM)
  - No external API dependencies

- **FAISS**:
  - Industry-standard vector similarity search
  - Optimized C++ implementation with Python bindings
  - Supports exact and approximate nearest neighbor search
  - Can scale to billions of vectors (not needed here, but future-proof)

### Extending the System

**Add More NIST Rules**: Simply append to `data/nist_rules.txt` (one per line)

**Use Different Standards**: Replace NIST rules with ISO, SOC2, GDPR, etc.

**Batch Processing**: Modify `main.py` to process multiple policy documents

**Custom Thresholds**: Adjust classification thresholds in `classify_similarity()`

**Different Embeddings**: Replace MiniLM with larger models like `all-mpnet-base-v2`

**Faster Inference**: Use quantized Phi-2 models or smaller LLMs like Phi-1.5

## References

1. **Sentence Transformers**: https://sbert.net/docs/quickstart.html
   - Embedding models for semantic similarity

2. **FAISS Documentation**: https://github.com/facebookresearch/faiss
   - Efficient similarity search and clustering

3. **Microsoft Phi-2**: https://huggingface.co/microsoft/phi-2
   - 2.7B parameter language model (MIT license)

4. **RAG Systems**: Retrieval-Augmented Generation combines retrieval (vector DB) with generation (LLM) for contextualized AI responses

## License

This project uses the following open-source components:
- **Phi-2**: MIT License (Microsoft)
- **sentence-transformers**: Apache 2.0 License
- **FAISS**: MIT License (Meta/Facebook AI Research)
- **Transformers**: Apache 2.0 License (Hugging Face)

The project code itself is provided as-is for educational and research purposes.

## Acknowledgments

Built using:
- Hugging Face Transformers ecosystem
- Facebook AI Research's FAISS library
- Sentence-Transformers by UKPLab
- Microsoft Research's Phi-2 model

This system demonstrates the power of local, privacy-preserving AI for enterprise compliance workflows.

---

**For support or issues, check the Troubleshooting section or consult the documentation for individual components.**
