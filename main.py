# -*- coding: utf-8 -*-
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
from datetime import datetime
import shutil, os

# Imports techniques
from security import Security
from ingest import ingest
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# CONFIGURATION DYNAMIQUE (Le secret du multi-projet)
# ==========================================
# Tu peux changer ces variables selon le projet (ZS ou BCP)
PROJECT_NAME = os.getenv("PROJECT_NAME", "ZS Art Studio")
PROJECT_ROLE = os.getenv("PROJECT_ROLE", "l'agent personnel et assistant de l'artiste ZS")
ADMIN_KEY = "Zidane2026"

# ==========================================
# ÉTAT GLOBAL
# ==========================================
rag_chain = None
logs = []

# ==========================================
# CONSTRUCTION DU RAG UNIVERSEL
# ==========================================

def build_chain():
    print(f"⏳ Initialisation du moteur pour : {PROJECT_NAME}...")
    
    # 1. Embeddings (on reste sur du local pour la perf)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 2. Vector Store
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    # Augmentation de 'k' pour plus de contexte bancaire ou design
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # 3. LLM (Llama 3.2 est parfait pour ton usage)
    llm = OllamaLLM(model="llama3.2", temperature=0.3) # Temperature basse pour éviter les hallucinations

    # 4. Prompt Dynamique Orienté Art & Commissions
    template = f"""
    Tu es {PROJECT_NAME}, {PROJECT_ROLE}.
    Ton rôle est de conseiller les clients sur les portraits (peinture, pastel) et la customisation de vêtements.

    RÈGLES ABSOLUES :
    1. SOIS TRÈS BREF ET CONCIS. Tes réponses ne doivent pas dépasser 2 ou 3 phrases.
    2. Va droit au but. Si on te demande un prix, donne le prix directement sans faire de long discours d'introduction.
    3. Si le client veut envoyer une photo, dis-lui de l'uploader via la zone d'envoi.
    4. Base-toi UNIQUEMENT sur ce contexte :
    {{context}}

    Question : {{question}}

    Réponse courte et directe :
    """
    prompt = PromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt 
        | llm 
        | StrOutputParser()
    )

# ==========================================
# DÉMARRAGE & LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_chain
    print(f"\n🚀 Démarrage du système {PROJECT_NAME}...")
    if os.path.exists("./chroma_db"):
        try:
            rag_chain = build_chain()
            print(f"✅ Système {PROJECT_NAME} opérationnel !")
        except Exception as e:
            print(f"❌ Erreur au chargement : {e}")
    else:
        print("⚠️ Base de données vide. En attente d'ingestion (Admin)...")
    yield
    print("👋 Shutdown : Nettoyage des ressources effectué.")

# ==========================================
# APPLICATION FASTAPI
# ==========================================

app = FastAPI(
    title=PROJECT_NAME,
    description=f"Plateforme GenAI pour {PROJECT_NAME}",
    version="1.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Question(BaseModel):
    message: str

# ==========================================
# ROUTES API
# ==========================================

@app.get("/")
def root():
    return FileResponse("index.html")

@app.get("/admin")
def admin_page():
    return FileResponse("admin.html")

@app.post("/chat")
async def chat(q: Question):
    global rag_chain
    if not rag_chain:
        return {"response": "⚠️ Système en attente de configuration. Veuillez uploader les documents sources."}

    # Sécurité (Zidane Security Engine)
    analysis = Security.analyze(q.message)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not analysis["safe"]:
        status = "DANGER" if analysis["threat_type"] == "INJECTION" else "WARNING"
        logs.append({"question": q.message, "status": status, "time": timestamp})
        
        if status == "DANGER":
            return {"response": "⚠️ Requête bloquée par le protocole de sécurité."}
        return {"response": "🔒 Attention : Veuillez ne pas partager de données sensibles."}

    # Génération de la réponse
    try:
        reply = rag_chain.invoke(analysis["clean_text"])
        logs.append({"question": q.message, "status": "OK", "time": timestamp})
        return {"response": reply}
    except Exception as e:
        return {"response": f"❌ Une erreur technique est survenue : {str(e)}"}

@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    global rag_chain
    upload_dir = "./docs"
    os.makedirs(upload_dir, exist_ok=True)

    for file in files:
        path = os.path.join(upload_dir, file.filename)
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)

    # L'ingestion transforme les PDF en vecteurs dans ./chroma_db
    success = ingest() 
    if success:
        rag_chain = build_chain() # On recharge la chaine avec les nouveaux docs
        return {"status": "ok", "message": f"{len(files)} document(s) intégré(s) à la mémoire."}
    return {"status": "error", "message": "Échec de l'ingestion des fichiers."}

@app.get("/status")
def get_status():
    return {
        "project": PROJECT_NAME,
        "database_ready": rag_chain is not None,
        "queries_handled": len(logs),
        "uptime_status": "🟢 Online"
    }

@app.get("/admin/dashboard")
def admin_dashboard(key: str):
    if key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Clé Admin invalide.")

    return {
        "stats": {
            "total": len(logs),
            "danger": len([l for l in logs if l["status"] == "DANGER"]),
            "warning": len([l for l in logs if l["status"] == "WARNING"]),
            "success": len([l for l in logs if l["status"] == "OK"]),
        },
        "logs": logs[-15:] # Les 15 derniers logs
    }

# Ajoute cet import en haut si besoin
import os

# Ajoute cette route à la fin de tes routes
@app.get("/admin/files")
def list_files(key: str):
    if key != ADMIN_KEY:
        raise HTTPException(status_code=403)
    
    docs_path = "./docs"
    if not os.path.exists(docs_path):
        return {"files": []}
    
    # On récupère la liste des fichiers .pdf
    files = [f for f in os.listdir(docs_path) if f.endswith('.pdf')]
    return {"files": files}


# Crée le dossier au démarrage
os.makedirs("./client_uploads", exist_ok=True)

@app.post("/client-upload")
async def client_upload(file: UploadFile = File(...)):
    # On ajoute un timestamp pour ne pas écraser les fichiers
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{file.filename}"
    path = f"./client_uploads/{filename}"
    
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # On log l'envoi dans tes logs admin
    logs.append({
        "question": f"📎 Fichier envoyé : {file.filename}",
        "status": "OK",
        "time": datetime.now().isoformat()
    })
    
    return {"status": "ok", "message": "Fichier reçu ! Zidane va s'en occuper."}        