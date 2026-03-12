import os
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from pathlib import Path

from config import settings
from utils import is_allowed_file, get_file_size
from rag_pipeline import get_rag_pipeline

# Initialize FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=settings.API_DESCRIPTION,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class QueryRequest(BaseModel):
    question: str
    k: int = 3

class UploadResponse(BaseModel):
    filename: str
    status: str
    message: str
    chunks_created: int = 0

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[dict]
    status: str

class StatsResponse(BaseModel):
    total_documents: int
    status: str

@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "api": settings.API_TITLE,
        "version": settings.API_VERSION
    }

@app.post("/upload", tags=["Documents"], response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload a single file for RAG processing"""
    try:
        # Validate file
        if not is_allowed_file(file.filename, settings.ALLOWED_EXTENSIONS):
            raise HTTPException(status_code=400, detail="File type not allowed")
        
        # Save file
        file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Check file size
        file_size = get_file_size(file_path)
        if file_size > settings.MAX_FILE_SIZE:
            os.remove(file_path)
            raise HTTPException(status_code=413, detail="File size exceeds maximum limit")
        
        # Process file with RAG pipeline
        pipeline = get_rag_pipeline()
        result = pipeline.add_document(file_path, file.filename)
        
        return UploadResponse(
            filename=file.filename,
            status=result["status"],
            message=result["message"],
            chunks_created=result.get("chunks_created", 0)
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/upload-multiple", tags=["Documents"])
async def upload_multiple_files(files: List[UploadFile] = File(...)):
    """Upload multiple files for RAG processing"""
    try:
        results = []
        for file in files:
            if not is_allowed_file(file.filename, settings.ALLOWED_EXTENSIONS):
                results.append({
                    "filename": file.filename,
                    "status": "error",
                    "message": "File type not allowed"
                })
                continue
            
            file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)
            
            file_size = get_file_size(file_path)
            if file_size > settings.MAX_FILE_SIZE:
                os.remove(file_path)
                results.append({
                    "filename": file.filename,
                    "status": "error",
                    "message": "File size exceeds maximum limit"
                })
                continue
            
            pipeline = get_rag_pipeline()
            result = pipeline.add_document(file_path, file.filename)
            results.append(result)
        
        return {"status": "completed", "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch upload failed: {str(e)}")

@app.post("/query", tags=["Q&A"], response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query uploaded documents using RAG"""
    try:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        pipeline = get_rag_pipeline()
        result = pipeline.query(request.question, request.k)
        
        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            status=result["status"]
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.get("/stats", tags=["Statistics"], response_model=StatsResponse)
async def get_vectorstore_stats():
    """Get vectorstore statistics"""
    try:
        pipeline = get_rag_pipeline()
        stats = pipeline.get_vectorstore_stats()
        
        return StatsResponse(
            total_documents=stats.get("total_documents", 0),
            status=stats.get("status", "unknown")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stats retrieval failed: {str(e)}")

@app.delete("/clear", tags=["Management"])
async def clear_vectorstore():
    """Clear all documents from vectorstore"""
    try:
        import shutil
        vectorstore_dir = settings.VECTORSTORE_DIR
        
        if os.path.exists(vectorstore_dir):
            shutil.rmtree(vectorstore_dir)
            os.makedirs(vectorstore_dir, exist_ok=True)
        
        return {
            "status": "success",
            "message": "Vectorstore cleared successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clear failed: {str(e)}")

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "service": settings.API_TITLE,
        "version": settings.API_VERSION,
        "description": settings.API_DESCRIPTION,
        "docs": "/docs",
        "redocs": "/redoc"
    }

if __name__ == "__main__":
    port = int(os.environ.get("PORT", settings.PORT))

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info"
    )
