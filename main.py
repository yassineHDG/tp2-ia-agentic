import os
import streamlit as st
from dotenv import load_dotenv

# LangChain
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.schema import Document

# Multimodal
from PIL import Image
from transformers import pipeline

# ==============================
# CONFIG
# ==============================

st.set_page_config(page_title="RAG Multimodal Chatbot")

st.title("💬 RAG Multimodal Chatbot")

# Load env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found in .env")
    st.stop()

# ==============================
# IMAGE CAPTIONING MODEL
# ==============================

@st.cache_resource
def load_caption_model():
    return pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")

captioner = load_caption_model()

# ==============================
# LOAD DOCUMENTS (TEXT + PDF)
# ==============================

def load_text_documents(folder):
    docs = []

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        if file.endswith(".pdf"):
            loader = PyPDFLoader(path)
            docs.extend(loader.load())

        elif file.endswith(".txt"):
            loader = TextLoader(path)
            docs.extend(loader.load())

    return docs

# ==============================
# LOAD IMAGES → TEXT
# ==============================

def load_images_as_documents(folder):
    image_docs = []

    for file in os.listdir(folder):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(folder, file)

            try:
                image = Image.open(path)
                caption = captioner(image)[0]["generated_text"]

                doc = Document(
                    page_content=f"Image description: {caption}",
                    metadata={"source": file}
                )

                image_docs.append(doc)

            except Exception as e:
                print(f"Error loading image {file}: {e}")

    return image_docs

# ==============================
# BUILD VECTOR STORE
# ==============================

@st.cache_resource
def build_vectorstore():

    docs = []

    # Load text + PDF
    docs.extend(load_text_documents("sources"))

    # Load images
    docs.extend(load_images_as_documents("sources"))

    # Split
    splitter = CharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)

    # Embeddings
    embeddings = OpenAIEmbeddings()

    # Vector DB
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore

vectorstore = build_vectorstore()

# ==============================
# RAG CHAIN
# ==============================

retriever = vectorstore.as_retriever()

llm = ChatOpenAI(model="gpt-4o-mini")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# ==============================
# CHAT UI
# ==============================

query = st.text_input("Pose ta question")

if query:
    with st.spinner("Réflexion en cours..."):
        response = qa_chain.run(query)
        st.write(response)