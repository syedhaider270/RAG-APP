
import os
import io
import hashlib
import importlib.metadata
import numpy as np
import streamlit as st

from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss


# ============================================================
# 1. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


# ============================================================
# 2. PDF READER IMPORT WITH FALLBACK
# ============================================================

# Try pypdf first. If unavailable, use PyPDF2 as a fallback.
# Both libraries are included in requirements.txt.

try:
    from pypdf import PdfReader
    PDF_LIBRARY = "pypdf"

except ImportError:

    try:
        from PyPDF2 import PdfReader
        PDF_LIBRARY = "PyPDF2"

    except ImportError:

        st.error(
            "Neither pypdf nor PyPDF2 is installed. "
            "Please check requirements.txt and Streamlit deployment logs."
        )

        st.code(
            "pypdf>=5.0.0,<7.0.0\n"
            "PyPDF2>=3.0.0,<4.0.0"
        )

        st.stop()


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.main-header {
    font-size: 2.2rem;
    font-weight: 700;
    color: #6366F1;
    text-align: center;
}

.sub-header {
    text-align: center;
    color: gray;
    margin-bottom: 25px;
}

div[data-testid="stMetric"] {
    background-color: rgba(99, 102, 241, 0.08);
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. SESSION STATE
# ============================================================

def initialize_session_state():

    defaults = {
        "messages": [],
        "document_hash": None,
        "faiss_index": None,
        "document_chunks": [],
        "document_name": None,
        "page_count": 0,
        "skipped_pages": 0
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# ============================================================
# 5. LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model(model_name):

    model = SentenceTransformer(model_name)

    return model


# ============================================================
# 6. EXTRACT PDF TEXT PAGE BY PAGE
# ============================================================

def extract_pdf_text(pdf_bytes):

    """
    Extract text from each PDF page.

    Empty and scanned pages are skipped.
    Scanned PDFs require OCR, which is not included.
    """

    pdf_file = io.BytesIO(pdf_bytes)

    reader = PdfReader(pdf_file)

    pages = []

    skipped_pages = 0

    total_pages = len(reader.pages)

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:

            extracted_text = page.extract_text() or ""

            extracted_text = extracted_text.strip()

            if not extracted_text:

                skipped_pages += 1

                continue

            pages.append({
                "page": page_number,
                "text": extracted_text
            })

        except Exception as error:

            skipped_pages += 1

            print(
                f"Page {page_number} extraction error: {error}"
            )

    return pages, total_pages, skipped_pages


# ============================================================
# 7. TEXT CHUNKING
# ============================================================

def split_text_into_chunks(
    pages,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    """
    Split PDF text into overlapping chunks.

    Each chunk retains its original PDF page number.
    """

    chunks = []

    step = chunk_size - overlap

    for page_data in pages:

        page_number = page_data["page"]

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = min(
                start + chunk_size,
                len(text)
            )

            chunk_text = text[start:end].strip()

            if chunk_text:

                formatted_chunk = (
                    f"[Page {page_number}]\n"
                    f"{chunk_text}"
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
# 8. CREATE FAISS VECTOR INDEX
# ============================================================

@st.cache_resource(show_spinner="Creating FAISS vector database...")
def create_faiss_index(
    document_hash,
    chunk_texts,
    model_name
):

    """
    Convert text chunks into embeddings and store them
    in a FAISS vector index.

    Normalized embeddings allow inner product search
    to work as cosine similarity search.
    """

    model = load_embedding_model(model_name)

    embeddings = model.encode(
        chunk_texts,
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


# ============================================================
# 9. RETRIEVE TOP 4 RELEVANT CHUNKS
# ============================================================

def retrieve_relevant_chunks(
    question,
    index,
    chunks,
    model
):

    """
    Convert the user question into an embedding
    and retrieve the top 4 matching PDF chunks.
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

    number_of_results = min(
        TOP_K,
        index.ntotal
    )

    scores, indices = index.search(
        question_embedding,
        number_of_results
    )

    retrieved_chunks = []

    for score, chunk_index in zip(
        scores[0],
        indices[0]
    ):

        if chunk_index < 0:
            continue

        chunk = chunks[int(chunk_index)].copy()

        chunk["similarity"] = float(score)

        retrieved_chunks.append(chunk)

    return retrieved_chunks


# ============================================================
# 10. GROQ API KEY
# ============================================================

def get_groq_api_key():

    """
    Read API key from Streamlit secrets or environment.
    """

    try:

        api_key = st.secrets.get("GROQ_API_KEY")

        if api_key:
            return api_key

    except Exception:
        pass

    return os.getenv("GROQ_API_KEY")


# ============================================================
# 11. GENERATE ANSWER USING GROQ
# ============================================================

def generate_answer(
    question,
    retrieved_chunks,
    chat_history,
    api_key
):

    """
    Generate an answer using only retrieved PDF context.

    Conversation history is used only to understand
    follow-up questions, not as factual evidence.
    """

    client = Groq(api_key=api_key)

    model_name = os.getenv(
        "GROQ_MODEL",
        DEFAULT_GROQ_MODEL
    )

    # Prepare retrieved context.
    context = ""

    for i, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        context += f"""
RETRIEVED CHUNK {i}

Original PDF Page: {chunk['page']}

Content:
{chunk['text']}

---------------------------
"""

    system_prompt = """
You are a strict PDF-based AI assistant.

You must answer questions using ONLY the retrieved
PDF context supplied in the current user message.

STRICT RULES:

1. Never use external knowledge or assumptions.

2. Every factual statement must be supported
   by the retrieved PDF context.

3. Cite the original PDF page number using:
   [page X]

4. If information is not available in the retrieved
   context, respond EXACTLY:

   I could not find this information in the uploaded document.

5. Never invent facts, figures, or citations.

6. Chat history may help understand follow-up questions,
   but it is NOT factual evidence.

7. If the current retrieved context does not contain
   enough information, use the exact missing-information
   response above.

8. Explain answers in clear, beginner-friendly language.

9. Do not claim that information is present in the
   entire PDF when it is not present in retrieved context.

The uploaded PDF context is your only source of truth.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Include only recent conversation turns.
    recent_history = chat_history[-6:]

    for message in recent_history:

        messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    # Current question and retrieved context.
    messages.append({

        "role": "user",

        "content": f"""
RETRIEVED PDF CONTEXT:

{context}

USER QUESTION:

{question}

Answer using only the retrieved context.
Include original PDF page citations.
"""

    })

    response = client.chat.completions.create(

        model=model_name,

        messages=messages,

        temperature=0.1,

        max_tokens=1500

    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("Groq returned an empty response.")

    return answer.strip()


# ============================================================
# 12. DISPLAY RETRIEVED CHUNKS
# ============================================================

def display_retrieved_chunks(
    chunks,
    unique_id,
    expanded=True
):

    """
    Classroom Mode:
    Display the exact chunks retrieved from FAISS
    and supplied to the Groq model.
    """

    with st.expander(
        "🎓 Classroom Mode — Retrieved PDF Chunks",
        expanded=expanded
    ):

        st.caption(
            "These are the exact retrieved chunks supplied "
            "to the AI model."
        )

        for i, chunk in enumerate(
            chunks,
            start=1
        ):

            st.markdown(
                f"**Chunk {i} | PDF Page {chunk['page']}**"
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
                key=f"{unique_id}_chunk_{i}"
            )


# ============================================================
# 13. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-header">📚 PDF AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">'
    'Upload your PDF and ask questions using AI'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 14. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("⚙️ Application Settings")

    st.subheader("Groq API")

    api_key = get_groq_api_key()

    if not api_key:

        api_key = st.text_input(
            "Enter Groq API Key",
            type="password"
        )

    st.divider()

    st.subheader("RAG Configuration")

    st.info(
        f"""
        Embedding Model: {EMBEDDING_MODEL}

        Chunk Size: {CHUNK_SIZE}

        Overlap: {CHUNK_OVERLAP}

        Retrieval K: {TOP_K}

        PDF Library: {PDF_LIBRARY}
        """
    )

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    if st.button(
        "🔄 Reset Application",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.document_hash = None

        st.session_state.faiss_index = None

        st.session_state.document_chunks = []

        st.session_state.document_name = None

        st.session_state.page_count = 0

        st.session_state.skipped_pages = 0

        st.rerun()


# ============================================================
# 15. PDF UPLOAD
# ============================================================

st.subheader("📄 Upload PDF Document")

uploaded_file = st.file_uploader(
    "Choose your PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    document_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    # Process only when the uploaded document changes.
    if document_hash != st.session_state.document_hash:

        try:

            with st.spinner("Processing PDF document..."):

                # Extract PDF text.
                pages, total_pages, skipped_pages = (
                    extract_pdf_text(pdf_bytes)
                )

                if not pages:

                    st.error(
                        "No extractable text found. "
                        "Your PDF may be scanned or empty. "
                        "OCR is not included."
                    )

                    st.stop()

                # Generate chunks.
                chunks = split_text_into_chunks(pages)

                if not chunks:

                    st.error("No valid chunks generated.")

                    st.stop()

                chunk_texts = [
                    chunk["text"]
                    for chunk in chunks
                ]

                # Create FAISS index.
                index = create_faiss_index(
                    document_hash,
                    chunk_texts,
                    EMBEDDING_MODEL
                )

                # Save processed document.
                st.session_state.document_hash = document_hash

                st.session_state.faiss_index = index

                st.session_state.document_chunks = chunks

                st.session_state.document_name = uploaded_file.name

                st.session_state.page_count = total_pages

                st.session_state.skipped_pages = skipped_pages

                # Reset history for a new document.
                st.session_state.messages = []

        except Exception as error:

            st.error(f"PDF processing failed: {error}")

            st.stop()


# ============================================================
# 16. DOCUMENT INFORMATION
# ============================================================

if st.session_state.faiss_index is not None:

    st.success(
        f"Document processed: {st.session_state.document_name}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Pages",
        st.session_state.page_count
    )

    col2.metric(
        "Total Chunks",
        len(st.session_state.document_chunks)
    )

    col3.metric(
        "Skipped Pages",
        st.session_state.skipped_pages
    )

    if st.session_state.skipped_pages > 0:

        st.warning(
            "Some pages had no extractable text. "
            "Scanned pages require OCR."
        )

    st.divider()


# ============================================================
# 17. CHAT INTERFACE
# ============================================================

if st.session_state.faiss_index is not None:

    st.subheader("💬 Ask Questions About Your PDF")

    # Display previous messages.
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if (
                message["role"] == "assistant"
                and message.get("chunks")
            ):

                display_retrieved_chunks(
                    message["chunks"],
                    unique_id=message["id"],
                    expanded=False
                )

    # Accept new question.
    user_question = st.chat_input(
        "Ask something about your PDF..."
    )

    if user_question:

        if not api_key:

            st.error(
                "Please enter your Groq API key in the sidebar."
            )

            st.stop()

        # Show user question.
        with st.chat_message("user"):

            st.markdown(user_question)

        # Save user message.
        st.session_state.messages.append({

            "role": "user",

            "content": user_question

        })

        try:

            # Load embedding model.
            embedding_model = load_embedding_model(
                EMBEDDING_MODEL
            )

            with st.spinner(
                "Retrieving document information and generating answer..."
            ):

                # Retrieve relevant chunks.
                retrieved_chunks = retrieve_relevant_chunks(
                    user_question,
                    st.session_state.faiss_index,
                    st.session_state.document_chunks,
                    embedding_model
                )

                if not retrieved_chunks:

                    raise ValueError(
                        "No relevant chunks found."
                    )

                # Generate answer.
                answer = generate_answer(
                    user_question,
                    retrieved_chunks,
                    st.session_state.messages[:-1],
                    api_key
                )

            # Generate unique ID for this response.
            response_id = (
                f"response_{len(st.session_state.messages)}"
            )

            with st.chat_message("assistant"):

                st.markdown(answer)

                display_retrieved_chunks(
                    retrieved_chunks,
                    unique_id=response_id,
                    expanded=True
                )

            # Save answer and exact retrieved chunks.
            st.session_state.messages.append({

                "role": "assistant",

                "content": answer,

                "chunks": retrieved_chunks,

                "id": response_id

            })

        except Exception as error:

            error_message = (
                f"Answer generation failed: {error}"
            )

            with st.chat_message("assistant"):

                st.error(error_message)

            st.session_state.messages.append({

                "role": "assistant",

                "content": error_message,

                "chunks": [],

                "id": f"error_{len(st.session_state.messages)}"

            })

else:

    st.info(
        "Please upload a PDF document to begin."
    )


# ============================================================
# 18. FOOTER
# ============================================================

st.divider()

st.caption(
    "PDF AI Assistant | Streamlit + Groq + FAISS + "
    "Sentence Transformers"
)
