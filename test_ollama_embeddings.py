#!/usr/bin/env python3
"""
Diagnostic script to test Ollama embedding functionality
"""
import time
from langchain_ollama import OllamaEmbeddings

def test_embeddings():
    print("Testing Ollama Embedding System")
    print("=" * 50)
    
    emb = OllamaEmbeddings(model='nomic-embed-text')
    
    # Test 1: Single embedding
    print("\n1. Testing single embedding...")
    try:
        result = emb.embed_query("test query")
        print(f"   ✓ Success! Dimension: {len(result)}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return
    
    # Test 2: Small batch
    print("\n2. Testing small batch (3 items)...")
    try:
        results = emb.embed_documents(['test 1', 'test 2', 'test 3'])
        print(f"   ✓ Success! Generated {len(results)} embeddings")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return
    
    # Test 3: Medium batch
    print("\n3. Testing medium batch (10 items)...")
    try:
        texts = [f"test document {i}" for i in range(10)]
        results = emb.embed_documents(texts)
        print(f"   ✓ Success! Generated {len(results)} embeddings")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return
    
    # Test 4: Larger batch with delays
    print("\n4. Testing larger batch (25 items) with delays...")
    try:
        texts = [f"test document {i} with more content to simulate real documents" for i in range(25)]
        results = []
        # Process in mini-batches of 5 with delays
        for i in range(0, len(texts), 5):
            batch = texts[i:i+5]
            print(f"   Processing mini-batch {i//5 + 1}/{(len(texts)-1)//5 + 1}...", end="")
            batch_results = emb.embed_documents(batch)
            results.extend(batch_results)
            print(" ✓")
            if i + 5 < len(texts):
                time.sleep(1)  # Small delay between batches
        print(f"   ✓ Success! Generated {len(results)} embeddings total")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return
    
    print("\n" + "=" * 50)
    print("All tests passed! Ollama embedding system is working.")
    print("\nRecommendations:")
    print("- Use batch size of 5 or smaller when creating vector stores")
    print("- Add delays between batches (1-2 seconds)")
    print("- Implement retry logic for failed batches")

if __name__ == "__main__":
    test_embeddings()

