import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


class RAGSystem:
    def __init__(self, data_folder: str = "data", vectorstore_path: str = "vectorstore", model_name: str = "llama3:8b"):
        """
        Initialize the RAG system with Sentence-Transformers for local embeddings
        
        Args:
            data_folder: Path to folder containing JSON files
            vectorstore_path: Path to save/load FAISS vectorstore
            model_name: Name of the Ollama LLM model to use
        """
        self.data_folder = data_folder
        self.vectorstore_path = Path(vectorstore_path)
        self.model_name = model_name
        
        # Use a lightweight Sentence-Transformer model for local embeddings
        # all-MiniLM-L6-v2 is fast, small, and works well for semantic search
        embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        print(f"Loading embedding model: {embedding_model_name}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={'device': 'cpu'}  # Use CPU by default
        )
        
        # LLM remains Ollama-based for generation
        self.llm = OllamaLLM(model=model_name)
        self.vectorstore = None
        self.qa_chain = None
        self.retriever = None
        
        # Create vectorstore directory if it doesn't exist
        self.vectorstore_path.mkdir(exist_ok=True)
        
    def load_json_data(self) -> List[Document]:
        """
        Load and process 4 specific JSON files, creating one document per item
        
        Returns:
            List of Document objects (one per member, plan, subscription, or message)
        """
        documents = []
        data_path = Path(self.data_folder)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Data folder '{self.data_folder}' not found")
        
        # Define the 4 files to load and their document types
        files_to_load = [
            ("Members.json", "member"),
            ("Subscription_Plans.json", "plan"),
            ("Subscriptions.json", "subscription"),
            ("Messages.json", "message")
        ]
        
        for filename, doc_type in files_to_load:
            file_path = data_path / filename
            
            if not file_path.exists():
                print(f"Warning: {filename} not found, skipping...")
                continue
            
            print(f"Loading {filename}...")
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Create one document per item in the JSON array
                for item in data:
                    # Convert JSON object to readable text
                    content = self._json_to_text(item, doc_type)
                    
                    # Create document with metadata
                    doc = Document(
                        page_content=content,
                        metadata={
                            "source": filename,
                            "type": doc_type,
                            "id": item.get("id", "unknown")
                        }
                    )
                    documents.append(doc)
                
                print(f"  Created {len([d for d in documents if d.metadata.get('type') == doc_type])} {doc_type} documents")
                
            except Exception as e:
                print(f"Error: Failed to load {filename}: {e}")
        
        print(f"\nLoaded {len(documents)} total documents from JSON files")
        return documents
    
    def _json_to_text(self, item: Dict[str, Any], doc_type: str) -> str:
        """
        Convert a JSON object to readable text for embedding
        
        Args:
            item: JSON object to convert
            doc_type: Type of document (member, plan, subscription, message)
            
        Returns:
            Readable text representation
        """
        text_parts = []
        
        if doc_type == "member":
            text_parts.append(f"Member: {item.get('first_name', '')} {item.get('last_name', '')}")
            text_parts.append(f"Email: {item.get('email', 'N/A')}")
            text_parts.append(f"Phone: {item.get('phone', 'N/A')}")
            if 'address' in item:
                addr = item['address']
                text_parts.append(f"Address: {addr.get('street', '')}, {addr.get('city', '')}, {addr.get('state', '')} {addr.get('zip_code', '')}")
            text_parts.append(f"Date of Birth: {item.get('date_of_birth', 'N/A')}")
            text_parts.append(f"Join Date: {item.get('join_date', 'N/A')}")
            if 'emergency_contact' in item:
                ec = item['emergency_contact']
                text_parts.append(f"Emergency Contact: {ec.get('name', 'N/A')} ({ec.get('relationship', 'N/A')}) - {ec.get('phone', 'N/A')}")
            text_parts.append(f"Member ID: {item.get('id', 'N/A')}")
            
        elif doc_type == "plan":
            text_parts.append(f"Subscription Plan: {item.get('name', 'N/A')}")
            text_parts.append(f"Description: {item.get('description', 'N/A')}")
            text_parts.append(f"Price: ${item.get('price', 0):.2f} per {item.get('billing_cycle', 'month')}")
            text_parts.append(f"Max Members: {item.get('max_members', 1)}")
            text_parts.append(f"Includes Coaching: {item.get('includes_coaching', False)}")
            if 'coaching_sessions_per_month' in item:
                text_parts.append(f"Coaching Sessions: {item.get('coaching_sessions_per_month')} per month")
            if 'features' in item and item['features']:
                text_parts.append(f"Features: {', '.join(item['features'])}")
            text_parts.append(f"Plan ID: {item.get('id', 'N/A')}")
            
        elif doc_type == "subscription":
            text_parts.append(f"Subscription ID: {item.get('id', 'N/A')}")
            text_parts.append(f"Plan ID: {item.get('plan_id', 'N/A')}")
            text_parts.append(f"Member IDs: {', '.join(item.get('member_ids', []))}")
            text_parts.append(f"Start Date: {item.get('start_date', 'N/A')}")
            text_parts.append(f"Status: {item.get('status', 'N/A')}")
            text_parts.append(f"Payment Method: {item.get('payment_method', 'N/A')}")
            text_parts.append(f"Auto Renew: {item.get('auto_renew', False)}")
            
        elif doc_type == "message":
            text_parts.append(f"Message ID: {item.get('id', 'N/A')}")
            text_parts.append(f"Member ID: {item.get('member_id', 'N/A')}")
            text_parts.append(f"Subject: {item.get('subject', 'N/A')}")
            text_parts.append(f"Message: {item.get('message', 'N/A')}")
            text_parts.append(f"Timestamp: {item.get('timestamp', 'N/A')}")
            text_parts.append(f"Status: {item.get('status', 'N/A')}")
            text_parts.append(f"Priority: {item.get('priority', 'N/A')}")
            text_parts.append(f"Category: {item.get('category', 'N/A')}")
        
        return "\n".join(text_parts)
    
    def create_or_load_vectorstore(self, documents: List[Document], force_recreate: bool = False):
        """
        Create FAISS vector store from documents or load existing one
        
        Args:
            documents: List of Document objects
            force_recreate: If True, recreate vectorstore even if it exists
        """
        vectorstore_file = self.vectorstore_path / "faiss_index"
        
        # Check if vectorstore already exists
        if not force_recreate and vectorstore_file.exists():
            print(f"Loading existing vectorstore from {self.vectorstore_path}...")
            try:
                self.vectorstore = FAISS.load_local(
                    str(vectorstore_file),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print(f"✓ Loaded vectorstore with {self.vectorstore.index.ntotal} documents")
                return
            except Exception as e:
                print(f"Warning: Could not load existing vectorstore: {e}")
                print("Creating new vectorstore...")
        
        # Create new vectorstore
        print("Creating vector store with Sentence-Transformers embeddings...")
        print(f"Embedding {len(documents)} documents...")
        
        # Create FAISS vectorstore - Sentence-Transformers is fast and local
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        # Save vectorstore to disk
        print(f"Saving vectorstore to {self.vectorstore_path}...")
        self.vectorstore.save_local(str(vectorstore_file))
        print(f"✓ Vector store created and saved with {len(documents)} documents!")
    
    def setup_qa_chain(self):
        """
        Set up the RetrievalQA chain using LCEL
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not created. Call create_or_load_vectorstore() first.")
        
        print("Setting up QA chain...")
        
        # Create retriever - retrieve top k chunks
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 50}  # Retrieve top 5 most relevant documents
        )
        
        # Create prompt template
        template = """You are a helpful assistant that answers questions based on the provided context about gym members, subscription plans, subscriptions, and messages.

Context information:
{context}

Question: {question}

Instructions:
- Answer the question using ONLY the information from the context above
- If the context contains information that answers the question, provide a clear and direct answer
- If the information is not in the context, say "I don't have information about that in the provided context"
- Be specific and include relevant details from the context when available (like names, IDs, dates, etc.)

Answer:"""
        
        prompt = PromptTemplate.from_template(template)
        
        # Format documents function
        def format_docs(docs):
            return "\n\n".join(f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs))
        
        # Create the chain using LCEL
        self.qa_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print("QA chain setup complete!")
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """
        Ask a question and get an answer using RAG
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary containing answer and source documents
        """
        if self.qa_chain is None:
            raise ValueError("QA chain not setup. Call setup_qa_chain() first.")
        
        print(f"Question: {question}")
        print("Processing...")
        
        # Get source documents
        try:
            source_docs = self.retriever.invoke(question)
        except Exception as e:
            print(f"\n[ERROR] Error during retrieval:")
            print(f"    Error type: {type(e).__name__}")
            print(f"    Error message: {str(e)}")
            raise
        
        # Debug: Show what was retrieved
        if source_docs:
            print(f"\nRetrieved {len(source_docs)} relevant documents:")
            for i, doc in enumerate(source_docs[:3], 1):  # Show first 3
                doc_type = doc.metadata.get('type', 'unknown')
                doc_id = doc.metadata.get('id', 'unknown')
                preview = doc.page_content[:150].replace('\n', ' ')
                print(f"  {i}. [{doc_type}] {doc_id[:8]}... - {preview}...")
        
        # Get answer
        try:
            answer = self.qa_chain.invoke(question)
        except Exception as e:
            print(f"\n[ERROR] Error during LLM call:")
            print(f"    Error type: {type(e).__name__}")
            print(f"    Error message: {str(e)}")
            raise
        
        print(f"\nAnswer: {answer}")
        print(f"Sources: {len(source_docs)} documents")
        
        return {
            "answer": answer,
            "source_documents": source_docs
        }
    
    def initialize_system(self, force_recreate: bool = False):
        """
        Initialize the complete RAG system
        
        Args:
            force_recreate: If True, recreate vectorstore even if it exists
        """
        print("=" * 60)
        print("Initializing RAG System")
        print("=" * 60)
        
        # Load data from JSON files
        documents = self.load_json_data()
        
        if not documents:
            raise ValueError("No documents loaded. Check your data folder and JSON files.")
        
        # Create or load vector store
        self.create_or_load_vectorstore(documents, force_recreate=force_recreate)
        
        # Setup QA chain
        self.setup_qa_chain()
        
        print("\n" + "=" * 60)
        print("RAG system initialized successfully!")
        print("=" * 60 + "\n")


def main():
    """
    Main function to demonstrate the RAG system
    """
    # Initialize RAG system
    rag = RAGSystem()
    
    try:
        # Initialize the system (won't recreate if vectorstore exists)
        rag.initialize_system()
        
        print("RAG System Ready! Ask questions about members, plans, subscriptions, and messages.")
        print("Type 'quit' to exit.\n")
        
        # Interactive Q&A loop
        while True:
            question = input("Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not question:
                continue
            
            try:
                result = rag.ask_question(question)
                print("\n" + "-" * 60 + "\n")
            except Exception as e:
                print(f"Error: {e}")
                print("\n" + "-" * 60 + "\n")
    
    except Exception as e:
        print(f"Failed to initialize RAG system: {e}")
        print("\nMake sure:")
        print("1. Ollama is running locally")
        print("2. You have the required JSON files in the 'data' folder:")
        print("   - Members.json")
        print("   - Subscription_Plans.json")
        print("   - Subscriptions.json")
        print("   - Messages.json")
        print("3. The Ollama model is available: llama3:8b")


if __name__ == "__main__":
    main()
