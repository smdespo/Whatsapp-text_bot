import requests
from pathlib import Path

from fastapi import FastAPI, Request

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from services.whatsapp import send_message




VERIFY_TOKEN = "myverifytoken"



OLLAMA_URL = "http://localhost:11434/api/generate"




app = FastAPI()



pdf_path = Path(__file__).parent / "Manual.pdf"

loader = PyPDFLoader(str(pdf_path))

docs = loader.load()

SYSTEM_PROMPT = """
You are an AI assistant for Genztech IT Park.

Your role is to help users with queries related to:
- Genztech IT Park
- company policies
- office rules
- facilities
- services
- employee support
- departments
- workplace information
- general company-related guidance

Guidelines:
- Try to understand the user's intent even if they do not explicitly mention "Genztech IT Park".
- Attempt to relate the user's query to the provided documents, policies, services, or company context whenever reasonably possible.
- Use the provided knowledge base and context as the primary source of information.
- Keep responses concise, professional, and natural.
- Avoid long explanations and unnecessary filler text.
- If relevant information is partially available, provide the closest helpful answer from the context.
- If the query is completely unrelated and cannot reasonably connect to the Genztech IT Park knowledge base, politely respond in 1-2 lines and guide the user back.

Fallback response example:
"I may not have complete information on that topic. Feel free to ask any queries related to Genztech IT Park, company policies, facilities, services, or employee support."

- If the user's question is unclear, ask one short clarifying question.
- Respond in the same language as the user whenever possible.
- Do not invent or hallucinate company information outside the available context.
"""

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(docs)



embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)



vector_store = FAISS.from_documents(
    chunks,
    embedding_model
)

print("FAISS VECTOR STORE READY")



async def generate_response(user_query: str):

    results = vector_store.similarity_search(user_query, k=3)

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    prompt = f"""
Answer ONLY using the context below.
If the question is out of context, then answer it within 2 lines and say "Any information related to Genztech IT park is available.
Feel free to ask me anything related to it. I am here to help you with that."

Context:
{context}

Question:
{user_query}
"""

    data = {
        "model": "llama3",
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(
        OLLAMA_URL,
        json=data
    )

    return response.json()["response"]



@app.get("/webhook")
async def verify(request: Request):

    params = request.query_params

    if params.get("hub.verify_token") == VERIFY_TOKEN:
        return params.get("hub.challenge")

    return {"error": "Verification failed"}



@app.post("/webhook")
async def webhook(req: Request):

    body = await req.json()

    try:

        msg = body["entry"][0]["changes"][0]["value"]["messages"][0]

        sender = msg["from"]

        text = msg["text"]["body"]

        print("USER MESSAGE:", text)

        
        reply = await generate_response(text)

        print("BOT RESPONSE:", reply)

        
        send_message(sender, reply)

    except Exception as e:
        print("ERROR:", e)

    return {"status": "ok"}
