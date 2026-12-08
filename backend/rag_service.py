import os
from google import genai
from dotenv import load_dotenv
from embedding_service import generate_embedding
from vector_store import search_embeddings

import time
from google.genai import errors


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

def search_relevant_products(question, top_k=3):

    query_embedding = generate_embedding(question)

    results = search_embeddings(
        query_embedding,
        top_k=top_k
    )

    documents = results["documents"][0]

    return documents
def generate_answer(question, context):

    prompt = f"""
You are an AI shopping assistant for an entrepreneur's product catalog.

Answer the user's question using only the product information
provided in the context. If the answer is not available in the context, say:

"I couldn't find this information in the available product documents."

Context:
{context}

User Question:
{question}

Give a clear and helpful answer.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    return response.text
def recommend_products(user_requirement):

    products = search_relevant_products(
        user_requirement,
        top_k=5
    )

    context = "\n\n".join(products)

    prompt = f"""
You are an AI shopping assistant.

Recommend the most suitable products based only on the
product information provided below.

User requirement:
{user_requirement}

Available product information:
{context}

For each recommended product, explain:
1. Product name
2. Price
3. Important features
4. Why it matches the user's requirement

If the available information is not enough, clearly say so.

Do not invent product details.
"""
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=prompt
            )
            return response.text

        except errors.ServerError as e:

            print("Gemini server error:", e)

            if attempt < 2:
                time.sleep(2 * (attempt + 1))
            else:
                return "Gemini service is temporarily unavailable. Please try again."

        except Exception as e:

            print("Recommendation error:", e)

            return "Unable to generate recommendations."

