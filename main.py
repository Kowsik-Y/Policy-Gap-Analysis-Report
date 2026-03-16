#!/usr/bin/env python3
"""
Offline Policy Gap Analysis System
====================================
This script implements a RAG (Retrieval-Augmented Generation) pipeline for
analyzing organizational policies against NIST security standards.

Pipeline:
1. Load NIST rules and organizational policies from data/ folder
2. Generate embeddings using sentence-transformers (MiniLM)
3. Build FAISS vector index for semantic search
4. For each policy clause:
   - Find most similar NIST rule via FAISS search
   - Classify gap as Adequate/Weak/Missing based on similarity
   - Use Phi-2 LLM to generate gap explanation and improvement suggestion
5. Save results to outputs/ folder

Requirements: 16GB RAM minimum, 10GB free disk space
First run will download ~6GB of models (15-30 minutes)
"""

import os
import sys
import faiss
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

def check_system_requirements():
    """Check if system meets minimum requirements."""
    print("Checking system requirements...")
    
    # Check if data files exist
    if not os.path.exists('data/nist_rules.txt'):
        print("ERROR: data/nist_rules.txt not found!")
        return False
    if not os.path.exists('data/org_policy.txt'):
        print("ERROR: data/org_policy.txt not found!")
        return False
    
    # Check if outputs directory exists
    os.makedirs('outputs', exist_ok=True)
    
    print("✓ System requirements check passed")
    return True

def load_data():
    """Load NIST rules and organizational policies from data files."""
    print("\nLoading data files...")
    
    with open('data/nist_rules.txt', 'r', encoding='utf-8') as f:
        nist_rules = [line.strip() for line in f if line.strip()]
    
    with open('data/org_policy.txt', 'r', encoding='utf-8') as f:
        org_policies = [line.strip() for line in f if line.strip()]
    
    if not nist_rules:
        raise ValueError("No NIST rules found in data/nist_rules.txt")
    if not org_policies:
        raise ValueError("No policy clauses found in data/org_policy.txt")
    
    print(f"✓ Loaded {len(nist_rules)} NIST rules")
    print(f"✓ Loaded {len(org_policies)} policy clauses")
    
    return nist_rules, org_policies

def build_faiss_index(nist_rules, embed_model):
    """
    Build FAISS vector index from NIST rules.
    
    Uses IndexFlatIP (Inner Product) which equals cosine similarity
    when embeddings are L2-normalized.
    """
    print("\nBuilding FAISS index...")
    print("Embedding NIST rules (this may take a moment)...")
    
    # Compute embeddings for NIST rules
    # normalize_embeddings=True ensures L2 normalization
    rule_embeddings = embed_model.encode(
        nist_rules,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    
    # Verify normalization (cosine similarity requires unit vectors)
    norms = np.linalg.norm(rule_embeddings, axis=1)
    assert np.allclose(norms, 1.0), "Embeddings not properly normalized!"
    
    # Build FAISS index (IndexFlatIP for inner product = cosine similarity)
    dimension = rule_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    
    # Add embeddings to index
    index.add(rule_embeddings.astype('float32'))
    
    print(f"✓ Indexed {index.ntotal} NIST rule embeddings in FAISS")
    print(f"  Embedding dimension: {dimension}")
    
    return index

def classify_similarity(similarity):
    """
    Classify policy-rule similarity into categories.
    
    Thresholds:
    - Adequate: similarity >= 0.8 (strong alignment)
    - Weak: 0.5 <= similarity < 0.8 (partial coverage)
    - Missing: similarity < 0.5 (significant gap)
    """
    if similarity >= 0.8:
        return "Adequate"
    elif similarity >= 0.5:
        return "Weak"
    else:
        return "Missing"

def analyze_policies(org_policies, nist_rules, index, embed_model, llm_model, tokenizer):
    """
    Analyze each policy clause against NIST rules.
    
    For each clause:
    1. Embed the clause
    2. Search FAISS for most similar NIST rule
    3. Classify the similarity gap
    4. Use LLM to generate explanation and improvement suggestion
    """
    print("\n" + "="*70)
    print("POLICY GAP ANALYSIS")
    print("="*70)
    
    # Open output files
    gap_report_file = open('outputs/gap_report.txt', 'w', encoding='utf-8')
    improved_file = open('outputs/improved_policy.txt', 'w', encoding='utf-8')
    
    # Write headers
    gap_report_file.write("POLICY GAP ANALYSIS REPORT\n")
    gap_report_file.write("="*70 + "\n")
    gap_report_file.write(f"Date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    gap_report_file.write(f"Total Policy Clauses Analyzed: {len(org_policies)}\n")
    gap_report_file.write("="*70 + "\n\n")
    
    improved_file.write("IMPROVED POLICY SUGGESTIONS\n")
    improved_file.write("="*70 + "\n")
    improved_file.write(f"Date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    improved_file.write("="*70 + "\n\n")
    
    # Analyze each policy clause
    for idx, clause in enumerate(org_policies, 1):
        print(f"\n[{idx}/{len(org_policies)}] Analyzing: {clause[:60]}...")
        
        # Embed the policy clause
        clause_emb = embed_model.encode(
            [clause],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Search FAISS for most similar NIST rule
        if index.ntotal == 0:
            print("ERROR: FAISS index is empty!")
            similarity = 0.0
            best_rule = "No rules indexed"
        else:
            distances, indices = index.search(clause_emb.astype('float32'), k=1)
            
            # Extract results (handle edge case of no matches)
            if indices[0].size > 0 and indices[0][0] >= 0:
                similarity = float(distances[0][0])
                best_rule = nist_rules[indices[0][0]]
            else:
                similarity = 0.0
                best_rule = "No match found"
        
        # Classify the gap
        status = classify_similarity(similarity)
        
        print(f"  Similarity: {similarity:.3f} → {status}")
        print(f"  Matched NIST rule: {best_rule[:60]}...")
        
        # Write to gap report
        gap_report_file.write(f"{'='*70}\n")
        gap_report_file.write(f"POLICY CLAUSE {idx}\n")
        gap_report_file.write(f"{'='*70}\n")
        gap_report_file.write(f"Clause: {clause}\n\n")
        gap_report_file.write(f"Closest NIST Rule: {best_rule}\n\n")
        gap_report_file.write(f"Similarity Score: {similarity:.4f}\n")
        gap_report_file.write(f"Classification: {status}\n\n")
        
        # Generate LLM explanation and improvement suggestion
        print("  Generating LLM analysis...")
        
        prompt = (
            f"You are a policy compliance analyst. Analyze the following:\n\n"
            f"ORGANIZATIONAL POLICY:\n{clause}\n\n"
            f"NIST SECURITY GUIDELINE:\n{best_rule}\n\n"
            f"TASK:\n"
            f"1. Explain any compliance gap between the policy and NIST guideline\n"
            f"2. Suggest an improved policy statement that fully addresses the NIST requirement\n\n"
            f"ANALYSIS:\n"
        )
        
        try:
            # Tokenize with truncation to avoid context window overflow
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024  # Leave room for generation
            )
            
            # Generate response (CPU inference, may take 30-60 seconds)
            with torch.inference_mode():
                outputs = llm_model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # Decode the generated text
            full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the generated part (after the prompt)
            if "ANALYSIS:" in full_output:
                suggestion = full_output.split("ANALYSIS:", 1)[1].strip()
            else:
                suggestion = full_output[len(prompt):].strip()
            
            # Limit length for readability
            if len(suggestion) > 500:
                suggestion = suggestion[:500] + "..."
            
            print(f"  ✓ LLM analysis complete")
            
        except Exception as e:
            print(f"  ⚠ LLM generation failed: {str(e)}")
            suggestion = f"[LLM generation failed: {str(e)}]"
        
        # Write to gap report
        gap_report_file.write(f"LLM ANALYSIS:\n{suggestion}\n\n")
        
        # Write to improved policy file
        improved_file.write(f"{'='*70}\n")
        improved_file.write(f"ORIGINAL CLAUSE {idx}:\n")
        improved_file.write(f"{clause}\n\n")
        improved_file.write(f"IMPROVED SUGGESTION:\n")
        improved_file.write(f"{suggestion}\n\n")
    
    # Close output files
    gap_report_file.close()
    improved_file.close()
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)

def main():
    """Main execution pipeline."""
    print("\n" + "="*70)
    print("OFFLINE POLICY GAP ANALYSIS SYSTEM")
    print("Using: FAISS + MiniLM + Phi-2")
    print("="*70)
    
    # Check system requirements
    if not check_system_requirements():
        sys.exit(1)
    
    # Load data
    try:
        nist_rules, org_policies = load_data()
    except Exception as e:
        print(f"\nERROR loading data: {str(e)}")
        sys.exit(1)
    
    # Initialize embedding model
    print("\nInitializing embedding model (MiniLM)...")
    print("First run will download ~80MB model...")
    try:
        embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✓ Embedding model loaded")
    except Exception as e:
        print(f"\nERROR loading embedding model: {str(e)}")
        sys.exit(1)
    
    # Build FAISS index
    try:
        index = build_faiss_index(nist_rules, embed_model)
    except Exception as e:
        print(f"\nERROR building FAISS index: {str(e)}")
        sys.exit(1)
    
    # Load Phi-2 LLM
    print("\nLoading Phi-2 language model...")
    print("⚠ First run will download ~5.5GB model (15-30 minutes)")
    print("⚠ This requires ~8-12GB RAM for CPU inference")
    print("Please be patient...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "microsoft/phi-2",
            trust_remote_code=True
        )
        # Fix: Phi-2 doesn't have a pad token by default
        tokenizer.pad_token = tokenizer.eos_token
        
        llm_model = AutoModelForCausalLM.from_pretrained(
            "microsoft/phi-2",
            torch_dtype=torch.float32,  # CPU requires float32
            trust_remote_code=True,
            device_map="cpu"
        )
        llm_model.eval()  # Set to evaluation mode
        
        print("✓ Phi-2 model loaded successfully")
        
    except Exception as e:
        print(f"\nERROR loading Phi-2 model: {str(e)}")
        print("\nTroubleshooting:")
        print("- Ensure you have 16GB+ RAM available")
        print("- Check internet connection for first download")
        print("- Try closing other applications to free memory")
        sys.exit(1)
    
    # Run policy analysis
    try:
        analyze_policies(
            org_policies,
            nist_rules,
            index,
            embed_model,
            llm_model,
            tokenizer
        )
    except Exception as e:
        print(f"\nERROR during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Success message
    print(f"\n✓ Gap report saved to: outputs/gap_report.txt")
    print(f"✓ Improved policies saved to: outputs/improved_policy.txt")
    print("\nThank you for using the Policy Gap Analysis System!")

if __name__ == "__main__":
    main()
