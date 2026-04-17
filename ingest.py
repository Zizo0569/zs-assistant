import os, shutil, glob
from langchain_community.document_loaders import PyPDFLoader, TextLoader # Ajout de TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def ingest(docs_folder="./docs", db_folder="./chroma_db"):
    # On cherche les PDF ET les TXT
    pdfs = glob.glob(f"{docs_folder}/*.pdf")
    txts = glob.glob(f"{docs_folder}/*.txt")
    all_files = pdfs + txts

    if not all_files:
        print("❌ Aucun fichier (PDF ou TXT) trouvé dans ./docs/")
        return False

    print(f"📄 {len(all_files)} fichier(s) trouvé(s) :")
    all_docs = []
    
    for file in all_files:
        print(f"   → {os.path.basename(file)}")
        if file.endswith('.pdf'):
            loader = PyPDFLoader(file)
        elif file.endswith('.txt'):
            loader = TextLoader(file, encoding='utf-8')
        all_docs.extend(loader.load())

    print(f"✅ {len(all_docs)} pages/documents chargés")
    
    # ... (le reste de ton code avec le splitter et Chroma reste exactement pareil) ...

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(all_docs)
    print(f"✅ {len(chunks)} chunks créés")

    if os.path.exists(db_folder):
        shutil.rmtree(db_folder)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_folder
    )
    print(f"✅ Base vectorielle prête !")
    return True

if __name__ == "__main__":
    ingest()