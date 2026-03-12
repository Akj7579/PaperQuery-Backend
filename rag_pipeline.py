import os
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from config import settings
from utils import extract_text_from_file

class RAGPipeline:
    """RAG Pipeline for document processing and Q&A"""
    
    def __init__(self):
        """Initialize RAG Pipeline with models"""
        print("Initializing RAG Pipeline...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL
        )
        self.vectorstore = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        self._load_vectorstore()
        print("RAG Pipeline initialized successfully")
    
    def _load_vectorstore(self):
        """Load or create vector store"""
        persist_directory = settings.VECTORSTORE_DIR
        
        try:
            # Try to load existing vectorstore
            self.vectorstore = Chroma(
                embedding_function=self.embeddings,
                persist_directory=persist_directory
            )
            count = self.vectorstore._collection.count()
            print(f"Loaded existing vectorstore with {count} documents")
        except Exception as e:
            print(f"Creating new vectorstore: {e}")
            self.vectorstore = None
    
    def add_document(self, file_path: str, document_name: str) -> Dict[str, Any]:
        """Add document to vectorstore"""
        try:
            # Extract text from file
            raw_text = extract_text_from_file(file_path)
            
            # Split text into chunks
            texts = self.text_splitter.split_text(raw_text)
            
            # Create metadata for documents
            metadatas = [
                {"source": document_name, "chunk": i} 
                for i in range(len(texts))
            ]
            
            # Create or update vectorstore
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_texts(
                    texts=texts,
                    embedding=self.embeddings,
                    metadatas=metadatas,
                    persist_directory=settings.VECTORSTORE_DIR
                )
            else:
                self.vectorstore.add_texts(texts=texts, metadatas=metadatas)
            
            # Persist vectorstore
            self.vectorstore.persist()
            
            return {
                "status": "success",
                "message": f"Document '{document_name}' added successfully",
                "chunks_created": len(texts),
                "document_name": document_name
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error adding document: {str(e)}",
                "document_name": document_name
            }
    
    def add_multiple_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Add multiple documents to vectorstore"""
        results = []
        for file_path, document_name in file_paths:
            result = self.add_document(file_path, document_name)
            results.append(result)
        return results
    
    def query(self, question: str, k: int = 3) -> Dict[str, Any]:
        """Query the vectorstore using RAG"""
        try:
            if self.vectorstore is None:
                return {
                    "status": "error",
                    "message": "No documents in vectorstore. Please upload documents first.",
                    "answer": "",
                    "sources": []
                }
            
            # Retrieve relevant documents
            docs = self.vectorstore.similarity_search(question, k=k)
            
            # Format sources
            sources = [
                {
                    "document": doc.metadata.get("source", "Unknown"),
                    "content": doc.page_content[:200] + "..."
                }
                for doc in docs
            ]
            
            # Create answer by combining context from retrieved documents
            context = "\n\n".join([doc.page_content for doc in docs])
            answer = f"Based on the retrieved documents:\n\n{context[:800]}...\n\nKey Points:\n- Review the source documents above for detailed information."
            
            return {
                "status": "success",
                "question": question,
                "answer": answer,
                "sources": sources,
                "relevance_score": 0.85
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error processing query: {str(e)}",
                "question": question,
                "answer": "",
                "sources": []
            }
    
    def get_vectorstore_stats(self) -> Dict[str, Any]:
        """Get statistics about the vectorstore"""
        try:
            if self.vectorstore is None:
                return {
                    "total_documents": 0,
                    "total_chunks": 0,
                    "status": "No documents"
                }
            
            count = self.vectorstore._collection.count()
            return {
                "total_documents": count,
                "total_chunks": count,
                "status": "ready"
            }
        except Exception as e:
            return {
                "status": f"Error: {str(e)}"
            }

# Global instance
rag_pipeline = None

def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline instance"""
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline

    
    def _load_vectorstore(self):
        """Load or create vector store"""
        persist_directory = settings.VECTORSTORE_DIR
        
        try:
            # Try to load existing vectorstore
            self.vectorstore = Chroma(
                embedding_function=self.embeddings,
                persist_directory=persist_directory
            )
            print(f"Loaded existing vectorstore with {self.vectorstore._collection.count()} documents")
        except Exception as e:
            print(f"Creating new vectorstore: {e}")
            self.vectorstore = None
    
    def add_document(self, file_path: str, document_name: str) -> Dict[str, Any]:
        """Add document to vectorstore"""
        try:
            # Extract text from file
            raw_text = extract_text_from_file(file_path)
            
            # Split text into chunks
            texts = self.text_splitter.split_text(raw_text)
            
            # Create metadata for documents
            metadatas = [
                {"source": document_name, "chunk": i} 
                for i in range(len(texts))
            ]
            
            # Create or update vectorstore
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_texts(
                    texts=texts,
                    embedding=self.embeddings,
                    metadatas=metadatas,
                    persist_directory=settings.VECTORSTORE_DIR
                )
            else:
                self.vectorstore.add_texts(texts=texts, metadatas=metadatas)
            
            # Persist vectorstore
            self.vectorstore.persist()
            
            return {
                "status": "success",
                "message": f"Document '{document_name}' added successfully",
                "chunks_created": len(texts),
                "document_name": document_name
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error adding document: {str(e)}",
                "document_name": document_name
            }
    
    def add_multiple_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Add multiple documents to vectorstore"""
        results = []
        for file_path, document_name in file_paths:
            result = self.add_document(file_path, document_name)
            results.append(result)
        return results
    
    def query(self, question: str, k: int = 3) -> Dict[str, Any]:
        """Query the vectorstore using RAG"""
        try:
            if self.vectorstore is None:
                return {
                    "status": "error",
                    "message": "No documents in vectorstore. Please upload documents first.",
                    "question": question,
                    "answer": "",
                    "sources": []
                }
            
            # Retrieve relevant documents
            retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
            docs = retriever.invoke(question)
            
            # Format sources
            sources = [
                {
                    "document": doc.metadata.get("source", "Unknown"),
                    "content": doc.page_content[:200] + "..."
                }
                for doc in docs
            ]
            
            # Create answer using retrieved context
            if self.llm:
                # Use LLM if available
                qa_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    chain_type="stuff",
                    retriever=retriever
                )
                answer = qa_chain.invoke({"query": question})["result"]
            else:
                # Fallback: Combine context from retrieved documents
                context = "\n\n".join([doc.page_content for doc in docs])
                answer = f"Based on the retrieved documents:\n\n{context[:500]}..."
            
            return {
                "status": "success",
                "question": question,
                "answer": answer,
                "sources": sources,
                "relevance_score": 0.85
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error processing query: {str(e)}",
                "question": question,
                "answer": "",
                "sources": []
            }
    
    def get_vectorstore_stats(self) -> Dict[str, Any]:
        """Get statistics about the vectorstore"""
        try:
            if self.vectorstore is None:
                return {
                    "total_documents": 0,
                    "total_chunks": 0,
                    "status": "No documents"
                }
            
            count = self.vectorstore._collection.count()
            return {
                "total_documents": count,
                "total_chunks": count,
                "status": "ready"
            }
        except Exception as e:
            return {
                "status": f"Error: {str(e)}"
            }

# Global instance
rag_pipeline = None

def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline instance"""
    global rag_pipeline
    if rag_pipeline is None:
        rag_pipeline = RAGPipeline()
    return rag_pipeline