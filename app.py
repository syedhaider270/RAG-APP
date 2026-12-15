
import os
import streamlit as st
import numpy as np

from pypdf import PdfReader
from groq import Groq
from sentence_transformers import SentenceTransformer

# Try importing FAISS
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.3-70b-versatile"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4


# =====================================================
# 2. LOAD EMBEDDING MODEL
# =====================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


# =====================================================
# 3. EXTRACT PDF TEXT
# =====================================================

def extract_text_from_pdf(uploaded_file):

    reader = PdfReader(uploaded_file)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    if not pages:
        raise ValueError(
            "No readable text found. "
            "The PDF may contain scanned images."
        )

    return pages


# =====================================================
# 4. CREATE TEXT CHUNKS
# =====================================================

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


# =====================================================
# 5. CREATE VECTOR DATABASE
# =====================================================

def create_vector_database(chunks):

    model = load_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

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

    if FAISS_AVAILABLE:

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)

        index.add(embeddings)

        return {
            "type": "faiss",
            "index": index
        }

    else:

        # NumPy fallback
        return {
            "type": "numpy",
            "index": embeddings
        }


# =====================================================
# 6. RETRIEVE RELEVANT CHUNKS
# =====================================================

def retrieve_chunks(question, chunks, vector_db):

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

    number_of_results = min(TOP_K, len(chunks))

    if vector_db["type"] == "faiss":

        scores, indices = vector_db["index"].search(
            question_embedding,
            number_of_results
        )

        selected_indices = indices[0]

    else:

        # NumPy cosine similarity
        embeddings = vector_db["index"]

        similarities = np.dot(
            embeddings,
            question_embedding[0]
        )

        selected_indices = np.argsort(
            similarities
        )[::-1][:number_of_results]

    retrieved_chunks = []

    for idx in selected_indices:

        if idx >= 0:

            retrieved_chunks.append(chunks[int(idx)])

    return retrieved_chunks


# =====================================================
# 7. GENERATE GROQ RESPONSE
# =====================================================

def generate_answer(question, retrieved_chunks, chat_history):

    api_key = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY")
    )

    if not api_key:
        raise ValueError(
            "Groq API key is missing. "
            "Add GROQ_API_KEY to Streamlit Secrets."
        )

    client = Groq(api_key=api_key)

    context = "\n\n".join([
        f"[Page {chunk['page']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    ])

    system_prompt = """
You are a helpful PDF document assistant.

Answer questions using ONLY the retrieved document context.

Rules:
1. Never use outside knowledge.
2. Never invent information.
3. If the answer is unavailable, respond exactly:

I could not find this information in the uploaded document

4. Cite supporting pages using [page X].
5. Keep answers clear and well structured.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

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

Question:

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


# =====================================================
# 8. SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# =====================================================
# 9. APPLICATION INTERFACE
# =====================================================

st.title("📚 PDF RAG Assistant")

st.write(
    "Upload a PDF document and ask questions "
    "based on its contents."
)

st.divider()


# =====================================================
# 10. SIDEBAR
# =====================================================

with st.sidebar:

    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    process_button = st.button(
        "Process PDF",
        use_container_width=True
    )

    st.divider()

    classroom_mode = st.checkbox(
        "Enable Classroom Mode"
    )

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    if st.button("Reset Application"):

        st.session_state.messages = []
        st.session_state.chunks = None
        st.session_state.vector_db = None
        st.session_state.document_name = None

        st.rerun()


# =====================================================
# 11. PROCESS PDF
# =====================================================

if process_button:

    if uploaded_file is None:

        st.warning("Please upload a PDF first.")

    else:

        try:

            with st.spinner("Extracting PDF text..."):

                pages = extract_text_from_pdf(
                    uploaded_file
                )

            with st.spinner("Creating text chunks..."):

                chunks = create_chunks(pages)

            if not chunks:
                raise ValueError("No text chunks were created.")

            with st.spinner("Creating embeddings and vector database..."):

                vector_db = create_vector_database(chunks)

            st.session_state.chunks = chunks
            st.session_state.vector_db = vector_db
            st.session_state.document_name = uploaded_file.name
            st.session_state.messages = []

            st.success("PDF processed successfully!")

        except Exception as e:

            st.error(f"PDF processing failed: {str(e)}")


# =====================================================
# 12. DOCUMENT INFORMATION
# =====================================================

if st.session_state.chunks is not None:

    st.success(
        f"Active document: {st.session_state.document_name}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Chunks",
        len(st.session_state.chunks)
    )

    col2.metric(
        "Embedding Model",
        "MiniLM-L6-v2"
    )

    col3.metric(
        "Vector Database",
        st.session_state.vector_db["type"].upper()
    )

    st.divider()


# =====================================================
# 13. DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            classroom_mode
            and message["role"] == "assistant"
            and message.get("retrieved_chunks")
        ):

            with st.expander("View Retrieved Chunks"):

                for i, chunk in enumerate(
                    message["retrieved_chunks"],
                    start=1
                ):

                    st.markdown(
                        f"**Chunk {i} — Page {chunk['page']}**"
                    )

                    st.write(chunk["text"])
                    st.divider()


# =====================================================
# 14. CHAT WITH PDF
# =====================================================

question = st.chat_input(
    "Ask a question about your PDF..."
)

if question:

    if (
        st.session_state.chunks is None
        or st.session_state.vector_db is None
    ):

        st.warning("Please process a PDF first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:

            with st.spinner("Searching document..."):

                retrieved_chunks = retrieve_chunks(
                    question,
                    st.session_state.chunks,
                    st.session_state.vector_db
                )

            with st.spinner("Generating AI response..."):

                answer = generate_answer(
                    question,
                    retrieved_chunks,
                    st.session_state.messages[:-1]
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "retrieved_chunks": retrieved_chunks
            })

            with st.chat_message("assistant"):

                st.markdown(answer)

                if classroom_mode:

                    with st.expander("View Retrieved Chunks"):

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
                f"An error occurred: {str(e)}"
            )
