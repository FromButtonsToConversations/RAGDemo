# RAG System with LangChain and Ollama

This project demonstrates a Retrieval-Augmented Generation (RAG) system built with LangChain and Ollama, running entirely locally on your machine.

## Features

- **Local Processing**: All operations run locally using Ollama and Sentence-Transformers
- **JSON Data Loading**: Automatically loads and processes JSON files from the data folder
- **Vector Search**: Uses FAISS for efficient similarity search
- **Interactive Q&A**: Command-line interface for asking questions about your data
- **Custom Embeddings**: Uses Sentence-Transformers (all-MiniLM-L6-v2) for text embeddings
- **Local LLM**: Uses Llama3:8b for generating responses

## Overview

This RAG system processes structured JSON data (members, subscription plans, subscriptions, and messages) and enables semantic search over this information using vector embeddings.

```mermaid
graph TB
    A[JSON Data Files] -->|Load & Parse| B[Convert to Documents]
    B -->|Create Embeddings| C[FAISS Vector Store]
    C -->|Store on Disk| D[Persistent Vector Database]
    
    E[User Question] -->|Query| F[Embed Question]
    F -->|Similarity Search| C
    C -->|Retrieve Top K| G[Relevant Documents]
    G -->|Context + Question| H[LLM Generation]
    H -->|Answer| I[Response to User]
    
    style C fill:#e1f5ff
    style D fill:#e1f5ff
    style H fill:#ffe1f5
```

## Prerequisites

1. **Python 3.8+** installed on your system
2. **Ollama** installed and running locally
3. Required Ollama models pulled locally

## Installation

1. **Clone or download this project**

2. **Install Python dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Install and setup Ollama**:
   - Download Ollama from [https://ollama.ai](https://ollama.ai)
   - Install and start the Ollama service
   - Pull the required models:
     ```bash
     ollama pull llama3:8b
     ```

   **Note**: The embedding model (`sentence-transformers/all-MiniLM-L6-v2`) will be automatically downloaded on first use by the Sentence-Transformers library.

## Project Structure

```
RAGProject/
├── data/                          # JSON data files
│   ├── Members.json              # Member information
│   ├── Subscription_Plans.json   # Subscription plan details
│   ├── Subscriptions.json        # Active subscriptions
│   ├── Messages.json             # Messages/communications
│   └── company_info.json         # Company information (optional)
├── vectorstore/                   # Vector database storage
│   └── faiss_index/              # FAISS index files
│       ├── index.faiss           # Vector index
│       └── index.pkl             # Metadata index
├── rag_system.py                 # Main RAG implementation
├── convert_json_to_markdown.py   # JSON to Markdown converter
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Creating the Vector Database

The vector database is the core of the RAG system. It stores your documents as high-dimensional vectors (embeddings) that enable semantic search.

### Step-by-Step Process

```mermaid
sequenceDiagram
    participant User
    participant RAGSystem
    participant JSONFiles
    participant EmbeddingModel
    participant FAISS
    
    User->>RAGSystem: Initialize System
    RAGSystem->>JSONFiles: Load JSON Files
    JSONFiles-->>RAGSystem: Raw JSON Data
    
    loop For Each JSON Item
        RAGSystem->>RAGSystem: Convert JSON to Text
        RAGSystem->>EmbeddingModel: Generate Embedding
        EmbeddingModel-->>RAGSystem: Vector Embedding
        RAGSystem->>FAISS: Add Document + Embedding
    end
    
    RAGSystem->>FAISS: Save to Disk
    FAISS-->>RAGSystem: Vector Database Created
    RAGSystem-->>User: System Ready
```

### Detailed Steps

#### Step 1: Prepare Your Data

Ensure your JSON files are in the `data/` folder:
- `Members.json` - Array of member objects
- `Subscription_Plans.json` - Array of subscription plan objects
- `Subscriptions.json` - Array of subscription objects
- `Messages.json` - Array of message objects

#### Step 2: Initialize the RAG System

When you run `python rag_system.py`, the system automatically:

1. **Loads JSON Files**: 
   - Scans the `data/` folder for the 4 required JSON files
   - Reads each file and parses the JSON arrays
   - Creates one document per item in each array

2. **Converts JSON to Documents**:
   - Each JSON object is converted to a readable text format
   - For example, a member object becomes:
     ```
     Member: John Doe
     Email: john@example.com
     Phone: 555-1234
     Address: 123 Main St, City, State 12345
     ...
     ```
   - Metadata is preserved (source file, type, ID)

3. **Generates Embeddings**:
   - Uses the `sentence-transformers/all-MiniLM-L6-v2` model
   - Each document is converted to a 384-dimensional vector
   - The embedding captures semantic meaning of the text
   - Process happens automatically using HuggingFace Embeddings

4. **Creates FAISS Index**:
   - All document embeddings are stored in a FAISS vector index
   - FAISS enables fast similarity search (milliseconds for thousands of documents)
   - Index structure optimized for cosine similarity search

5. **Saves to Disk**:
   - Vector store is saved to `vectorstore/faiss_index/`
   - Two files are created:
     - `index.faiss` - The actual vector index
     - `index.pkl` - Document metadata and mapping
   - **Important**: Once created, the vector store is reused on subsequent runs

#### Step 3: Verification

After initialization, you'll see output like:
```
Loading Members.json...
  Created 50 member documents
Loading Subscription_Plans.json...
  Created 3 plan documents
...
Loaded 150 total documents from JSON files
Creating vector store with Sentence-Transformers embeddings...
Embedding 150 documents...
Saving vectorstore to vectorstore...
✓ Vector store created and saved with 150 documents!
```

### Vector Database Architecture

```mermaid
graph LR
    subgraph "Vector Database Structure"
        A[Document 1] -->|Embed| B[Vector 1: 384 dims]
        C[Document 2] -->|Embed| D[Vector 2: 384 dims]
        E[Document N] -->|Embed| F[Vector N: 384 dims]
        
        B --> G[FAISS Index]
        D --> G
        F --> G
        
        G --> H[index.faiss<br/>Vector Storage]
        G --> I[index.pkl<br/>Metadata Storage]
    end
    
    style G fill:#e1f5ff
    style H fill:#ffe1f5
    style I fill:#ffe1f5
```

### Key Concepts

- **Embeddings**: Numerical representations of text that capture semantic meaning. Similar documents have similar embeddings.
- **FAISS**: Facebook AI Similarity Search library - efficient for similarity search in high-dimensional spaces.
- **Persistent Storage**: The vector database is saved to disk, so you don't need to recreate it every time.
- **Incremental Updates**: Currently, the system recreates the entire index. To add new data, delete the `vectorstore/faiss_index/` folder and rerun.

### Force Recreating the Vector Database

If you've updated your JSON files and want to rebuild the vector database:

1. **Option 1**: Delete the vector store folder:
   ```bash
   rm -rf vectorstore/faiss_index/
   ```
   Then run `python rag_system.py` again.

2. **Option 2**: Modify the code to pass `force_recreate=True`:
   ```python
   rag.initialize_system(force_recreate=True)
   ```

---

## How the Vector Database is Used to Answer Queries

When you ask a question, the RAG system uses the vector database to find relevant information and generate an answer.

### Query Processing Flow

```mermaid
sequenceDiagram
    participant User
    participant RAGSystem
    participant EmbeddingModel
    participant VectorDB
    participant Retriever
    participant LLM
    
    User->>RAGSystem: Ask Question
    RAGSystem->>EmbeddingModel: Embed Question
    EmbeddingModel-->>RAGSystem: Question Vector
    
    RAGSystem->>VectorDB: Similarity Search
    VectorDB->>VectorDB: Compare with All Vectors
    VectorDB-->>RAGSystem: Top K Similar Documents
    
    RAGSystem->>Retriever: Format Retrieved Docs
    Retriever-->>RAGSystem: Context String
    
    RAGSystem->>LLM: Context + Question + Prompt
    LLM-->>RAGSystem: Generated Answer
    RAGSystem-->>User: Return Answer + Sources
```

### Detailed Process

#### Step 1: Embed the Question

When you ask a question like "What subscription plans are available?", the system:

1. **Converts Question to Vector**:
   - Uses the same embedding model (`sentence-transformers/all-MiniLM-L6-v2`)
   - Converts your question text to a 384-dimensional vector
   - This vector represents the semantic meaning of your question

#### Step 2: Similarity Search

The system searches the vector database:

1. **Computes Similarity**:
   - Compares the question vector with all document vectors in the FAISS index
   - Uses cosine similarity (measures angle between vectors)
   - Higher similarity = more relevant document

2. **Retrieves Top K Documents**:
   - Retrieves the top 50 most similar documents (configurable via `k` parameter)
   - These are the documents most semantically related to your question
   - The system automatically ranks them by relevance

3. **Example Retrieval**:
   ```
   Question: "What are the pricing options?"
   
   Retrieved Documents:
   1. [plan] Subscription Plan: Basic Plan - Price: $29.99 per month
   2. [plan] Subscription Plan: Premium Plan - Price: $49.99 per month
   3. [plan] Subscription Plan: Enterprise Plan - Price: $99.99 per month
   ...
   ```

#### Step 3: Format Context

The retrieved documents are formatted into a context string:

```python
Context information:
Document 1:
Subscription Plan: Basic Plan
Description: Basic features for individuals
Price: $29.99 per month
...

Document 2:
Subscription Plan: Premium Plan
Description: Advanced features for power users
Price: $49.99 per month
...
```

#### Step 4: Generate Answer

The LLM (Llama3:8b) receives:

1. **Prompt Template**:
   ```
   You are a helpful assistant that answers questions based on the provided context.
   
   Context information:
   {context}
   
   Question: {question}
   
   Instructions:
   - Answer using ONLY the information from the context
   - Be specific and include relevant details
   ```

2. **Generation Process**:
   - The LLM analyzes the context and question
   - Generates a response based on the retrieved information
   - Returns a natural language answer

#### Step 5: Return Results

The system returns:
- **Answer**: The generated response
- **Source Documents**: The documents used to generate the answer
- **Metadata**: Source file, document type, and ID for each source

### Complete Query Flow Diagram

```mermaid
graph TB
    subgraph "Query Processing"
        A[User Question] --> B[Embed Question<br/>384-dim vector]
        B --> C[FAISS Similarity Search]
        
        subgraph "Vector Database"
            D[Document Vectors]
            E[Metadata]
        end
        
        C --> D
        D -->|Top K Results| F[Retrieve Documents]
        F --> E
        
        F --> G[Format Context]
        G --> H[LLM Prompt:<br/>Context + Question]
        H --> I[Llama3:8b<br/>Generates Answer]
        I --> J[Return Answer + Sources]
    end
    
    style C fill:#e1f5ff
    style D fill:#ffe1f5
    style I fill:#fff5e1
```

### Why This Works

1. **Semantic Understanding**: Embeddings capture meaning, not just keywords. So "pricing" matches "cost", "price", "subscription fee", etc.

2. **Relevance Ranking**: FAISS automatically ranks results by similarity, ensuring the most relevant information is retrieved first.

3. **Context-Aware Answers**: By providing the LLM with relevant context, it can generate accurate, specific answers rather than generic responses.

4. **Source Attribution**: You can see exactly which documents were used to generate each answer, enabling verification.

### Example Query Walkthrough

**Question**: "Who has a premium subscription?"

1. **Question Embedding**: Converted to vector `[0.23, -0.45, 0.12, ...]` (384 dimensions)

2. **Similarity Search**: 
   - Compares with all subscription and member document vectors
   - Finds documents mentioning "premium" or "Premium Plan"
   - Retrieves top matches

3. **Retrieved Documents**:
   ```
   [subscription] Plan ID: plan_2, Member IDs: member_123, Status: active
   [member] Member: Jane Smith, Email: jane@example.com
   [plan] Subscription Plan: Premium Plan, Price: $49.99
   ```

4. **LLM Generation**:
   - Processes context and question
   - Generates: "Jane Smith (member_123) has an active Premium Plan subscription..."

5. **Response**: Returns answer with source document references

---

## Usage

1. **Start the RAG system**:

   ```bash
   python rag_system.py
   ```

2. **First Run**:
   - The system will create the vector database (this may take a few minutes)
   - You'll see progress messages as documents are embedded
   - The vector store is saved for future use

3. **Subsequent Runs**:
   - The system loads the existing vector database (much faster)
   - No need to recreate unless you've updated your data

4. **Ask questions about your data**:

   ```
   Your question: What subscription plans are available?
   Your question: Who has a premium subscription?
   Your question: What messages were sent by member_123?
   Your question: What is the price of the Basic Plan?
   ```

5. **Exit the system**:
   Type `quit`, `exit`, or `q` to exit

## How It Works - Complete RAG Pipeline

```mermaid
graph TB
    subgraph "Data Ingestion Phase"
        A[JSON Files] --> B[Parse JSON]
        B --> C[Convert to Text Documents]
        C --> D[Generate Embeddings]
        D --> E[FAISS Vector Store]
        E --> F[Save to Disk]
    end
    
    subgraph "Query Phase"
        G[User Question] --> H[Embed Question]
        H --> I[Similarity Search in FAISS]
        I --> J[Retrieve Top K Documents]
        J --> K[Format Context]
        K --> L[LLM Generation]
        L --> M[Answer + Sources]
    end
    
    F -.->|Load| I
    
    style E fill:#e1f5ff
    style I fill:#e1f5ff
    style L fill:#ffe1f5
```

## Customizing Your Data

To use your own data:

1. **Add JSON files** to the `data/` folder with the required structure:
   - `Members.json` - Array of member objects
   - `Subscription_Plans.json` - Array of plan objects
   - `Subscriptions.json` - Array of subscription objects
   - `Messages.json` - Array of message objects

2. **Delete existing vector store** (if you want to rebuild):
   ```bash
   rm -rf vectorstore/faiss_index/
   ```

3. **Restart the system** to load new data:
   ```bash
   python rag_system.py
   ```

The system will automatically process any JSON files in the data folder.

## Example Questions

Based on the sample data, you can ask:

- "What subscription plans are available?"
- "Who has a premium subscription?"
- "What is the price of the Basic Plan?"
- "What messages were sent by member_123?"
- "What are the features of the Premium Plan?"
- "Which members joined in 2024?"
- "What is the status of subscription sub_456?"

## Troubleshooting

### Common Issues

1. **Ollama not running**:
   - Make sure Ollama service is started
   - Check if models are pulled: `ollama list`
   - Verify Ollama is accessible: `ollama serve`

2. **Model not found**:
   - Pull required models: `ollama pull llama3:8b`
   - The embedding model downloads automatically on first use

3. **No data loaded**:
   - Ensure JSON files exist in the `data/` folder:
     - `Members.json`
     - `Subscription_Plans.json`
     - `Subscriptions.json`
     - `Messages.json`
   - Check file permissions
   - Verify JSON files are valid (not corrupted)

4. **Vector database issues**:
   - If vector store is corrupted, delete `vectorstore/faiss_index/` and recreate
   - Ensure you have write permissions in the `vectorstore/` directory
   - Check disk space (vector store can be several MB)

5. **Slow responses**:
   - First run may be slower as models load
   - Embedding generation takes time on CPU
   - Consider using GPU for faster embeddings (requires CUDA setup)
   - LLM inference speed depends on your hardware

### Performance Tips

- **Use SSD storage** for better FAISS performance
- **Ensure sufficient RAM** for model loading (recommended: 8GB+)
- **Close other applications** to free up resources
- **First query** may be slower as models initialize
- **Subsequent queries** are faster as models stay in memory

### Debugging

If you encounter errors:

1. **Check the error message** - it usually indicates what's missing
2. **Verify Ollama is running**: `curl http://localhost:11434/api/tags`
3. **Check model availability**: `ollama list`
4. **Verify data files**: Ensure JSON files are valid and in the correct location
5. **Check Python dependencies**: `pip install -r requirements.txt`

## Dependencies

- `langchain`: Core LangChain framework
- `langchain-community`: Community integrations
- `langchain-ollama`: Ollama integration
- `langchain-core`: Core LangChain components
- `faiss-cpu`: CPU-based vector search
- `ollama`: Ollama Python client
- `sentence-transformers`: HuggingFace Sentence-Transformers for embeddings
- `torch`: PyTorch (required by sentence-transformers)
- `transformers`: HuggingFace Transformers library

## Technical Details

### Embedding Model
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensions**: 384
- **Speed**: Fast inference on CPU
- **Quality**: Good balance between speed and accuracy

### Vector Store
- **Technology**: FAISS (Facebook AI Similarity Search)
- **Index Type**: L2 distance (Euclidean) or cosine similarity
- **Storage**: Persistent on disk
- **Retrieval**: Top K similarity search

### LLM
- **Model**: Llama3:8b (via Ollama)
- **Type**: Large Language Model for text generation
- **Context Window**: Handles retrieved documents + question
- **Temperature**: Default (deterministic responses)

## License

This project is for educational purposes. Feel free to modify and use as needed.

## Contributing

Feel free to submit issues and enhancement requests!
