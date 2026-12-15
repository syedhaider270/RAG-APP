
import os
import hashlib
import numpy as np
import streamlit as st

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
import faiss


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PDF AI Assistant | RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

# Lightweight sentence-transformer embedding model.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Change this model through the GROQ_MODEL environment variable
# or Streamlit secrets if you want to use another Groq model.
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #4F46E5;
        text-align: center;
        margin-bottom: 5px;
    }

    .sub-header {
        text-align: center;
        color: #888888;
        margin-bottom: 30px;
    }

    .info-card {
        padding: 15px;
        border-radius: 10px;
        background-color: rgba(99, 102, 241, 0.08);
        margin-bottom: 10px;
    }

    .stButton button {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SESSION STATE INITIALIZATION
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_document_hash" not in st.session_state:
    st.session_state.current_document_hash = None

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = []

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "page_count" not in st.session_state:
    st.session_state.page_count = 0

if "skipped_pages" not in st.session_state:
    st.session_state.skipped_pages = 0


# ============================================================
# 4. LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model(model_name):
    """
    Load the Sentence Transformer model once.

    Streamlit caches this resource so that the model
    does not reload on every user interaction.
    """

    model = SentenceTransformer(model_name)
    return model


# ============================================================
# 5. PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(pdf_bytes):
    """
    Extract text from a PDF page by page.

    Empty pages and scanned pages are skipped.
    Scanned PDFs require OCR, which is intentionally
    not included in this application.

    Returns:
        pages: List of dictionaries containing page text.
        total_pages: Total number of PDF pages.
        skipped_pages: Number of pages without extractable text.
    """

    import io

    pdf_file = io.BytesIO(pdf_bytes)
    reader = PdfReader(pdf_file)

    pages = []
    skipped_pages = 0

    total_pages = len(reader.pages)

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text() or ""
            text = text.strip()

            # Skip pages without extractable text.
            if not text:
                skipped_pages += 1
                continue

            pages.append({
                "page": page_number,
                "text": text
            })

        except Exception as error:
            # One problematic page should not stop PDF processing.
            skipped_pages += 1
            st.warning(
                f"Could not extract page {page_number}: {error}"
            )

    return pages, total_pages, skipped_pages


# ============================================================
# 6. TEXT CHUNKING
# ============================================================

def split_text_into_chunks(
    pages,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """
    Split extracted PDF text into overlapping chunks.

    Each chunk retains its original PDF page number.

    Chunk size: 800 characters.
    Overlap: 100 characters.

    Pages are chunked independently to preserve page citations.
    """

    chunks = []

    step = chunk_size - overlap

    for page_data in pages:

        page_number = page_data["page"]
        text = page_data["text"]

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:

                # Prefix every chunk with its original page number.
                formatted_chunk = (
                    f"[Page {page_number}]\n{chunk_text}"
                )

                chunks.append({
                    "text": formatted_chunk,
                    "page": page_number
                })

            if end >= len(text):
                break

            start += step

    return chunks


# ============================================================
# 7. GENERATE EMBEDDINGS AND CREATE FAISS INDEX
# ============================================================

@st.cache_resource(show_spinner="Creating FAISS vector index...")
def create_faiss_index(document_hash, chunk_texts, model_name):
    """
    Generate embeddings and create a FAISS index.

    The resulting FAISS index is cached by document hash
    and model name, avoiding unnecessary re-indexing.
    """

    model = load_embedding_model(model_name)

    # Generate embeddings for all document chunks.
    embeddings = model.encode(
        chunk_texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True
    )

    # FAISS requires float32 vectors.
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Create a cosine-similarity-compatible index.
    # Vectors are normalized, so inner product = cosine similarity.
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Store embeddings inside FAISS.
    index.add(embeddings)

    return index


# ============================================================
# 8. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ============================================================

def retrieve_relevant_chunks(question, index, chunks, model):
    """
    Retrieve the top 4 most relevant chunks from FAISS.

    The question is converted into an embedding and
    compared against the stored document embeddings.
    """

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    # Retrieve up to four results.
    number_of_results = min(TOP_K, index.ntotal)

    scores, indices = index.search(
        question_embedding,
        number_of_results
    )

    retrieved_chunks = []

    for score, chunk_index in zip(scores[0], indices[0]):

        if chunk_index < 0:
            continue

        chunk = chunks[int(chunk_index)].copy()

        chunk["similarity"] = float(score)

        retrieved_chunks.append(chunk)

    return retrieved_chunks


# ============================================================
# 9. GROQ API CONFIGURATION
# ============================================================

def get_groq_api_key():
    """
    Read the Groq API key securely.

    Priority:
    1. Streamlit secrets
    2. Environment variable
    3. User-provided key in sidebar
    """

    try:
        api_key = st.secrets.get("GROQ_API_KEY")
        if api_key:
            return api_key
    except Exception:
        pass

    return os.getenv("GROQ_API_KEY")


def generate_answer(
    question,
    retrieved_chunks,
    chat_history,
    api_key
):
    """
    Generate an answer using Groq.

    The model receives:
    - Strict system instructions.
    - Retrieved PDF context.
    - Recent conversation history.
    - Current user question.

    Only the retrieved PDF context is considered evidence.
    Chat history is provided only to resolve follow-up references.
    """

    client = Groq(api_key=api_key)

    model_name = os.getenv(
        "GROQ_MODEL",
        DEFAULT_GROQ_MODEL
    )

    # Build the retrieved context.
    context = ""

    for i, chunk in enumerate(retrieved_chunks, start=1):

        context += f"""
--- Retrieved Chunk {i} ---
Page: {chunk['page']}
Content:
{chunk['text']}
"""

    # Strict grounding instructions.
    system_prompt = """
You are a strict PDF-based AI assistant.

Your task is to answer the user's questions using ONLY
the information contained in the retrieved PDF context.

STRICT RULES:

1. Never use external knowledge, assumptions, or information
   that is not explicitly supported by the retrieved context.

2. If the answer cannot be found in the retrieved context,
   respond EXACTLY with:

   I could not find this information in the uploaded document.

3. Do not invent facts, figures, explanations, or references.

4. Cite the original PDF page number for every factual claim
   using this format: [page X].

5. If information comes from multiple pages, cite each
   relevant page separately.

6. Conversation history may help you understand follow-up
   questions, but it is NOT a source of factual evidence.

7. If the retrieved context does not contain sufficient
   evidence to answer a question, use the exact missing-
   information response above.

8. Explain answers clearly and in a beginner-friendly way.

9. You may organize answers using headings, bullet points,
   numbered steps, and examples, but examples must be
   supported by the retrieved context.

Remember: The uploaded PDF is your ONLY source of truth.
"""

    # Keep recent conversation history to control token usage.
    recent_history = chat_history[-6:]

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Add recent conversation for follow-up question understanding.
    for message in recent_history:

        messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    # Add current retrieved context and question.
    messages.append({
        "role": "user",
        "content": f"""
RETRIEVED PDF CONTEXT:

{context}

CURRENT QUESTION:

{question}

Answer strictly using the retrieved PDF context.
Include page citations.
"""
    })

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.1,
        max_tokens=1500
    )

    return response.choices[0].message.content.strip()


# ============================================================
# 10. MAIN USER INTERFACE
# ============================================================

st.markdown(
    '<div class="main-header">📚 PDF AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">'
    'Upload a PDF and ask questions based on its content'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 11. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.subheader("Groq API Configuration")

    api_key = get_groq_api_key()

    if not api_key:

        api_key = st.text_input(
            "Enter Groq API Key",
            type="password",
            help="Get your API key from console.groq.com"
        )

    st.divider()

    st.subheader("Embedding Configuration")

    st.info(
        f"""
        **Embedding Model**

        {EMBEDDING_MODEL}

        **Chunk Size:** {CHUNK_SIZE}

        **Chunk Overlap:** {CHUNK_OVERLAP}

        **Retrieval Top K:** {TOP_K}
        """
    )

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Reset Application", use_container_width=True):

        st.session_state.messages = []
        st.session_state.current_document_hash = None
        st.session_state.faiss_index = None
        st.session_state.document_chunks = []
        st.session_state.document_name = None
        st.session_state.page_count = 0
        st.session_state.skipped_pages = 0

        st.rerun()


# ============================================================
# 12. PDF UPLOAD
# ============================================================

st.subheader("📄 Upload Your PDF Document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help="Upload a text-based PDF document."
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    # Generate a unique hash for the uploaded PDF.
    document_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Only process a document if it has changed.
    if document_hash != st.session_state.current_document_hash:

        try:

            with st.spinner("Processing your PDF document..."):

                # Extract PDF text.
                pages, total_pages, skipped_pages = extract_pdf_text(
                    pdf_bytes
                )

                if not pages:
                    st.error(
                        "No extractable text found. "
                        "The PDF may be scanned or empty. "
                        "OCR is not included in this application."
                    )
                    st.stop()

                # Split document into overlapping chunks.
                chunks = split_text_into_chunks(pages)

                if not chunks:
                    st.error("No valid text chunks were generated.")
                    st.stop()

                # Prepare text for embedding generation.
                chunk_texts = [
                    chunk["text"] for chunk in chunks
                ]

                # Generate and cache FAISS index.
                faiss_index = create_faiss_index(
                    document_hash,
                    chunk_texts,
                    EMBEDDING_MODEL
                )

                # Save document information in session state.
                st.session_state.current_document_hash = document_hash
                st.session_state.faiss_index = faiss_index
                st.session_state.document_chunks = chunks
                st.session_state.document_name = uploaded_file.name
                st.session_state.page_count = total_pages
                st.session_state.skipped_pages = skipped_pages

                # Do not mix conversation history between documents.
                st.session_state.messages = []

        except Exception as error:

            st.error(f"PDF processing failed: {error}")
            st.stop()


# ============================================================
# 13. DOCUMENT INFORMATION
# ============================================================

if st.session_state.faiss_index is not None:

    st.success(
        f"Successfully processed: {st.session_state.document_name}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total PDF Pages",
        st.session_state.page_count
    )

    col2.metric(
        "Text Chunks",
        len(st.session_state.document_chunks)
    )

    col3.metric(
        "Skipped Pages",
        st.session_state.skipped_pages
    )

    if st.session_state.skipped_pages > 0:

        st.warning(
            f"{st.session_state.skipped_pages} pages had no "
            "extractable text. Scanned pages require OCR."
        )

    st.divider()


# ============================================================
# 14. CHAT HISTORY DISPLAY
# ============================================================

if st.session_state.faiss_index is not None:

    st.subheader("💬 Chat with Your PDF")

    # Display existing conversation.
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            # Display retrieved chunks with assistant answers.
            if message["role"] == "assistant" and message.get("chunks"):

                with st.expander(
                    "🎓 Classroom Mode — View Retrieved PDF Chunks"
                ):

                    st.caption(
                        "These are the exact chunks retrieved from "
                        "FAISS and supplied to the Groq model."
                    )

                    for i, chunk in enumerate(
                        message["chunks"],
                        start=1
                    ):

                        st.markdown(
                            f"**Retrieved Chunk {i} — "
                            f"PDF Page {chunk['page']}**"
                        )

                        st.caption(
                            f"Similarity Score: "
                            f"{chunk['similarity']:.4f}"
                        )

                        st.text_area(
                            label=f"Chunk {i} Content",
                            value=chunk["text"],
                            height=150,
                            disabled=True,
                            key=(
                                f"chunk_{message['id']}_{i}"
                            )
                        )

    # ========================================================
    # 15. USER QUESTION AND ANSWER GENERATION
    # ========================================================

    user_question = st.chat_input(
        "Ask a question about your uploaded PDF..."
    )

    if user_question:

        if not api_key:

            st.error(
                "Please enter your Groq API key in the sidebar."
            )
            st.stop()

        # Display user's question.
        with st.chat_message("user"):

            st.markdown(user_question)

        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        try:

            # Load cached embedding model.
            embedding_model = load_embedding_model(
                EMBEDDING_MODEL
            )

            with st.spinner(
                "Searching the PDF and generating your answer..."
            ):

                # Retrieve the most relevant document chunks.
                retrieved_chunks = retrieve_relevant_chunks(
                    user_question,
                    st.session_state.faiss_index,
                    st.session_state.document_chunks,
                    embedding_model
                )

                if not retrieved_chunks:
                    raise ValueError(
                        "No relevant document chunks were retrieved."
                    )

                # Generate grounded answer using Groq.
                answer = generate_answer(
                    user_question,
                    retrieved_chunks,
                    st.session_state.messages[:-1],
                    api_key
                )

            # Display generated answer.
            with st.chat_message("assistant"):

                st.markdown(answer)

                # Classroom teaching feature.
                with st.expander(
                    "🎓 Classroom Mode — View Retrieved PDF Chunks",
                    expanded=True
                ):

                    st.caption(
                        f"FAISS retrieved {len(retrieved_chunks)} "
                        f"chunk(s). Maximum requested: {TOP_K}."
                    )

                    for i, chunk in enumerate(
                        retrieved_chunks,
                        start=1
                    ):

                        st.markdown(
                            f"**Retrieved Chunk {i} — "
                            f"PDF Page {chunk['page']}**"
                        )

                        st.caption(
                            f"Similarity Score: "
                            f"{chunk['similarity']:.4f}"
                        )

                        st.text_area(
                            label=f"Retrieved Chunk {i} Content",
                            value=chunk["text"],
                            height=150,
                            disabled=True,
                            key=f"new_chunk_{len(st.session_state.messages)}_{i}"
                        )

            # Save answer and exact retrieved chunks.
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "chunks": retrieved_chunks,
                "id": len(st.session_state.messages)
            })

        except Exception as error:

            error_message = (
                f"An error occurred while generating the answer: {error}"
            )

            with st.chat_message("assistant"):
                st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "chunks": []
            })

else:

    st.info(
        "👆 Please upload a PDF document to start chatting."
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        PDF AI Assistant | Built with Streamlit, Groq,
        Sentence Transformers and FAISS
    </div>
    """,
    unsafe_allow_html=True
)
