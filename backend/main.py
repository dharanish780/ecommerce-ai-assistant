
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import io
from PyPDF2 import PdfReader

try:
    from .chunking import chunk_text
    from .embedding_service import generate_embedding
    from .vector_store import store_embeddings
    from .rag_service import (
        search_relevant_products,
        generate_answer,
        recommend_products
    )
except ImportError:
    from chunking import chunk_text
    from embedding_service import generate_embedding
    from vector_store import store_embeddings
    from rag_service import (
        search_relevant_products,
        generate_answer,
        recommend_products
    )


app = FastAPI(
    title="E-Commerce AI Assistant",
    description="AI-powered product recommendation API",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str


class RecommendationRequest(BaseModel):
    user_requirement: str


@app.get("/")
def home():
    return {
        "message": "E-Commerce AI Assistant API is running"
    }


# 1. Upload and process PDF document
@app.post("/process-document")
async def process_document(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file"
        )

    try:
        contents = await file.read()

        reader = PdfReader(io.BytesIO(contents))

        text = ""

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in this PDF"
            )

        chunks = chunk_text(text)

        embeddings = []

        for chunk in chunks:
            embedding = generate_embedding(chunk)
            embeddings.append(embedding)

        # Store all embeddings once, after generating them
        store_embeddings(chunks, embeddings)

        return {
            "message": "PDF processed successfully",
            "file": file.filename,
            "chunk_count": len(chunks)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# 2. Ask questions
@app.post("/ask")
def ask_question(request: QuestionRequest):

    relevant_products = search_relevant_products(
        request.question
    )

    context = "\n\n".join(relevant_products)

    answer = generate_answer(
        request.question,
        context
    )

    return {
        "question": request.question,
        "answer": answer
    }


# 3. Search products
@app.post("/search")
def search_products(request: QuestionRequest):

    relevant_products = search_relevant_products(
        request.question
    )

    return {
        "question": request.question,
        "results": relevant_products
    }


# 4. Recommend products
@app.post("/recommend")
def recommend(request: RecommendationRequest):

    result = recommend_products(
        request.user_requirement
    )

    return result
