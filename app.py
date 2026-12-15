
import os
import re
import streamlit as st
import numpy as np
import faiss

from pypdf import PdfReader
from groq import Groq
from sentence_transformers import SentenceTransformer


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)


# =========================================================
# 2. APPLICATION SETTINGS
# =========================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODEL = "llama-3.3-70b-versatile"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4


# =========================================================
# 3. LOAD EMBEDDING MODEL
# =========================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


# =========================================================
# 4. PDF TEXT EXTRACTION
# =========================================================

def extract_text_from_pdf(uploaded_file):

    pdf_reader = PdfReader(uploaded_file)

    pages = []

    for page_number, page in enumerate(
        pdf_reader.pages,
        start=1
    ):

        text = page.extract_text()

        if text and text.strip():

            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    if not pages:
        raise ValueError(
            "No readable text found in this PDF. "
            "The document may contain scanned images. "
            "Please upload a text-based PDF."
        )

    return pages


# =========================================================
# 5. TEXT CHUNKING
# =========================================================

def create_chunks(pages):

    chunks = []

    for page in pages:

        text = page["text"]
        page_number = page["page"]

        start = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "page": page_number
                })

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


# =========================================================
# 6. CREATE FAISS VECTOR DATABASE
# =========================================================

def create_vector_database(chunks):

    model = load_embedding_model()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# =========================================================
# 7. RETRIEVE RELEVANT CHUNKS
# =========================================================

def retrieve_chunks(question, chunks, index):

    model = load_embedding_model()

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    number_of_results = min(
        TOP_K,
        len(chunks)
    )

    scores, indices = index.search(
        question_embedding,
        number_of_results
    )

    retrieved_chunks = []

    for idx in indices[0]:

        if idx >= 0:

            retrieved_chunks.append(
                chunks[idx]
            )

    return retrieved_chunks


# =========================================================
# 8. GROQ AI RESPONSE
# =========================================================

def generate_answer(question, retrieved_chunks, chat_history):

    api_key = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY")
    )

    if not api_key:
        raise ValueError(
            "Groq API key is missing. "
            "Add GROQ_API_KEY in Streamlit Secrets."
        )

    client = Groq(api_key=api_key)

    context = "\n\n".join([
        f"[Page {chunk['page']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    ])

    system_prompt = """
You are a helpful PDF document assistant.

Answer the user's question using ONLY the information
provided in the retrieved document context.

Rules:

1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer is not available in the context, respond
   exactly with:

   I could not find this information in the uploaded document

4. Include page references in your answers using this format:
   [page X]

5. Keep answers clear, accurate, and well structured.
6. If multiple pages support the answer, cite all relevant pages.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Include recent conversation history
    for message in chat_history[-6:]:

        if message["role"] in ["user", "assistant"]:

            messages.append({
                "role": message["role"],
                "content": message["content"]
            })

    messages.append({
        "role": "user",
        "content": f"""
Retrieved document context:

{context}

User question:

{question}
"""
    })

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.1,
        max_tokens=1500
    )

    return response.choices[0].message.content


# =========================================================
# 9. SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# =========================================================
# 10. APPLICATION INTERFACE
# =========================================================

st.title("📚 PDF RAG Assistant")

st.write(
    "Upload a PDF document and ask questions about its content. "
    "The AI will retrieve relevant information from your document."
)

st.divider()


# =========================================================
# 11. SIDEBAR
# =========================================================

with st.sidebar:

    st.header("📄 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    process_button = st.button(
        "Process PDF",
        use_container_width=True
    )

    st.divider()

    classroom_mode = st.checkbox(
        "Enable Classroom Mode",
        value=False
    )

    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    if st.button(
        "Reset Application",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.chunks = None
        st.session_state.faiss_index = None
        st.session_state.document_name = None

        st.rerun()


# =========================================================
# 12. PROCESS UPLOADED PDF
# =========================================================

if process_button:

    if uploaded_file is None:

        st.warning("Please upload a PDF document first.")

    else:

        try:

            with st.spinner("Extracting PDF text..."):

                pages = extract_text_from_pdf(
                    uploaded_file
                )

            with st.spinner("Creating text chunks..."):

                chunks = create_chunks(pages)

            if not chunks:
                raise ValueError(
                    "No text chunks could be created."
                )

            with st.spinner(
                "Creating embeddings and FAISS database..."
            ):

                index = create_vector_database(chunks)

            st.session_state.chunks = chunks
            st.session_state.faiss_index = index
            st.session_state.document_name = uploaded_file.name

            st.session_state.messages = []

            st.success("PDF processed successfully!")

        except Exception as e:

            st.error(f"PDF processing failed: {str(e)}")


# =========================================================
# 13. DOCUMENT INFORMATION
# =========================================================

if st.session_state.chunks is not None:

    st.success(
        f"Active document: {st.session_state.document_name}"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Text Chunks",
            len(st.session_state.chunks)
        )

    with col2:
        st.metric(
            "Embedding Model",
            "MiniLM-L6-v2"
        )

    st.divider()


# =========================================================
# 14. DISPLAY CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            classroom_mode
            and message["role"] == "assistant"
            and message.get("retrieved_chunks")
        ):

            with st.expander(
                "🔍 View Retrieved Document Chunks"
            ):

                for i, chunk in enumerate(
                    message["retrieved_chunks"],
                    start=1
                ):

                    st.markdown(
                        f"**Chunk {i} — Page {chunk['page']}**"
                    )

                    st.write(chunk["text"])

                    st.divider()


# =========================================================
# 15. CHAT INPUT
# =========================================================

question = st.chat_input(
    "Ask a question about your PDF..."
)


if question:

    if (
        st.session_state.chunks is None
        or st.session_state.faiss_index is None
    ):

        st.warning(
            "Please upload and process a PDF document first."
        )

    else:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:

            with st.spinner(
                "Searching your document..."
            ):

                retrieved_chunks = retrieve_chunks(
                    question,
                    st.session_state.chunks,
                    st.session_state.faiss_index
                )

            with st.spinner(
                "Generating AI response..."
            ):

                answer = generate_answer(
                    question,
                    retrieved_chunks,
                    st.session_state.messages[:-1]
                )

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "retrieved_chunks": retrieved_chunks
            })

            with st.chat_message("assistant"):

                st.markdown(answer)

                if classroom_mode:

                    with st.expander(
                        "🔍 View Retrieved Document Chunks"
                    ):

                        for i, chunk in enumerate(
                            retrieved_chunks,
                            start=1
                        ):

                            st.markdown(
                                f"**Chunk {i} — Page {chunk['page']}**"
                            )

                            st.write(chunk["text"])

                            st.divider()

        except Exception as e:

            st.error(
                f"An error occurred while generating the answer: {str(e)}"
            )

