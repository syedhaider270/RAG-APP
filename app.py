
# ============================================================
# PDF RAG APPLICATION
# Streamlit + Groq + FAISS + Sentence Transformers
# ============================================================

import os
import io
import hashlib
import importlib
import numpy as np
import streamlit as st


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
# 2. CHECK AND IMPORT DEPENDENCIES
# ============================================================

def import_dependency(module_name, package_name):
    """
    Import a package safely and provide a useful error
    if the package is missing from the deployment.
    """

    try:
        return importlib.import_module(module_name)

    except ImportError as error:

        st.error(
            f"Required package '{package_name}' is not installed."
        )

        st.code(
            f"Add this line to requirements.txt:\n"
            f"{package_name}"
        )

        st.caption(
            f"Original import error: {error}"
        )

        st.stop()


# Import PDF library.
pypdf = import_dependency("pypdf", "pypdf")
PdfReader = pypdf.PdfReader

# Import Groq SDK.
groq_module = import_dependency("groq", "groq")
Groq = groq_module.Groq

# Import FAISS.
faiss = import_dependency("faiss", "faiss-cpu")

# Import Sentence Transformers.
sentence_transformers = import_dependency(
    "sentence_transformers",
    "sentence-transformers"
)

SentenceTransformer = sentence_transformers.SentenceTransformer


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: #6366F1;
}

.sub-title {
    text-align: center;
    color: gray;
    margin-bottom: 25px;
}

div[data-testid="stMetric"] {
    background: rgba(99, 102, 241, 0.08);
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. SESSION STATE
# ============================================================

def initialize_session_state():

    default_values = {
        "messages": [],
        "document_hash": None,
        "faiss_index": None,
        "document_chunks": [],
        "document_name": None,
        "total_pages": 0,
        "skipped_pages": 0
    }

    for key, value in default_values.items():

        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# ============================================================
# 5. LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model(model_name):

    """
    Load embedding model once and cache it.
    """

    model = SentenceTransformer(model_name)

    return model


# ============================================================
# 6. PDF EXTRACTION
# ============================================================

def extract_pdf_text(pdf_bytes):

    """
    Extract PDF text page by page.

    Pages without extractable text are skipped.
    Scanned PDF pages require OCR and are not processed.
    """

    reader = PdfReader(io.BytesIO(pdf_bytes))

    extracted_pages = []

    skipped_pages = 0

    total_pages = len(reader.pages)

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:

            text = page.extract_text() or ""

            text = text.strip()

            if not text:

                skipped_pages += 1

                continue

            extracted_pages.append({

                "page": page_number,

                "text": text

            })

        except Exception as error:

            skipped_pages += 1

            print(
                f"Error extracting page {page_number}: {error}"
            )

    return extracted_pages, total_pages, skipped_pages


# ============================================================
# 7. TEXT CHUNKING
# ============================================================

def split_text_into_chunks(pages):

    """
    Split PDF text into chunks.

    Chunk size = 800 characters.
    Overlap = 100 characters.

    Each chunk contains its original page number.
    """

    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for page_data in pages:

        page_number = page_data["page"]

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = min(
                start + CHUNK_SIZE,
                len(text)
            )

            chunk_text = text[start:end].strip()

            if chunk_text:

                formatted_text = (
                    f"[Page {page_number}]\n"
                    f"{chunk_text}"
                )

                chunks.append({

                    "text": formatted_text,

                    "page": page_number

                })

            if end >= len(text):
                break

            start += step

    return chunks


# ============================================================
# 8. CREATE FAISS VECTOR DATABASE
# ============================================================

@st.cache_resource(show_spinner="Creating FAISS vector database...")
def create_faiss_index(
    document_hash,
    chunk_texts,
    model_name
):

    """
    Generate embeddings and store them in FAISS.

    Normalized vectors allow cosine similarity search
    using FAISS inner product.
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
# 9. RETRIEVE TOP 4 CHUNKS
# ============================================================

def retrieve_chunks(
    question,
    index,
    chunks,
    model
):

    """
    Retrieve the four most relevant PDF chunks.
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

    k = min(TOP_K, index.ntotal)

    scores, indices = index.search(
        question_embedding,
        k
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
# 10. GROQ API KEY CONFIGURATION
# ============================================================

def get_api_key():

    """
    Read Groq API key from Streamlit secrets
    or environment variables.
    """

    try:

        key = st.secrets.get("GROQ_API_KEY")

        if key:
            return key

    except Exception:
        pass

    return os.getenv("GROQ_API_KEY", "")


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
    Send retrieved PDF context to Groq.

    The model must answer strictly using the
    currently retrieved PDF context.
    """

    client = Groq(api_key=api_key)

    model_name = os.getenv(
        "GROQ_MODEL",
        DEFAULT_GROQ_MODEL
    )

    # Prepare context from retrieved chunks.
    context = ""

    for number, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        context += f"""
RETRIEVED CHUNK {number}

PDF PAGE: {chunk['page']}

CONTENT:
{chunk['text']}

---------------------------
"""

    # Strict system prompt.
    system_prompt = """
You are a strict PDF-based question-answering assistant.

Your ONLY source of factual information is the
retrieved PDF context provided in the current question.

STRICT INSTRUCTIONS:

1. Answer only using the retrieved PDF context.

2. Never use external knowledge, assumptions,
   or information from your training data.

3. Cite the original PDF page number for every
   factual claim using [page X].

4. If the answer is not supported by the retrieved
   context, respond EXACTLY:

I could not find this information in the uploaded document.

5. Never invent facts, numbers, or page references.

6. Conversation history is only for understanding
   follow-up questions. It is not factual evidence.

7. If a follow-up question cannot be answered from
   the current retrieved context, use the exact
   missing-information response.

8. Use simple, beginner-friendly explanations.

The retrieved PDF context is your only source of truth.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Include recent history for conversational continuity.
    for message in chat_history[-6:]:

        messages.append({

            "role": message["role"],

            "content": message["content"]

        })

    # Current question and retrieved evidence.
    messages.append({

        "role": "user",

        "content": f"""
RETRIEVED PDF CONTEXT:

{context}

USER QUESTION:

{question}

Answer strictly from the retrieved PDF context.
Provide original page citations.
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

        raise ValueError(
            "Groq returned an empty response."
        )

    return answer.strip()


# ============================================================
# 12. CLASSROOM MODE
# ============================================================

def display_retrieved_chunks(chunks, unique_id):

    """
    Display the exact chunks sent to Groq.
    """

    with st.expander(
        "🎓 Classroom Mode — View Retrieved Chunks",
        expanded=True
    ):

        st.caption(
            "These are the exact PDF chunks retrieved "
            "from FAISS and supplied to the Groq model."
        )

        for number, chunk in enumerate(
            chunks,
            start=1
        ):

            st.markdown(
                f"**Chunk {number} | Page {chunk['page']}**"
            )

            st.caption(
                f"Similarity Score: {chunk['similarity']:.4f}"
            )

            st.text_area(
                f"Retrieved Chunk {number}",
                value=chunk["text"],
                height=150,
                disabled=True,
                key=f"{unique_id}_{number}"
            )


# ============================================================
# 13. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">📚 PDF AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Upload a PDF document and ask questions using AI'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 14. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.subheader("Groq API Configuration")

    api_key = get_api_key()

    if not api_key:

        api_key = st.text_input(
            "Enter Groq API Key",
            type="password"
        )

    st.divider()

    st.subheader("RAG Configuration")

    st.info(
        f"""
        **Embedding Model**

        {EMBEDDING_MODEL}

        **Chunk Size:** {CHUNK_SIZE}

        **Overlap:** {CHUNK_OVERLAP}

        **Retrieval K:** {TOP_K}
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

        st.session_state.total_pages = 0

        st.session_state.skipped_pages = 0

        st.rerun()


# ============================================================
# 15. PDF UPLOAD
# ============================================================

st.subheader("📄 Upload PDF Document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    document_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    # Process only when a new PDF is uploaded.
    if document_hash != st.session_state.document_hash:

        try:

            with st.spinner("Processing PDF..."):

                pages, total_pages, skipped_pages = (
                    extract_pdf_text(pdf_bytes)
                )

                if not pages:

                    st.error(
                        "No extractable text found. "
                        "This PDF may be scanned or empty."
                    )

                    st.stop()

                chunks = split_text_into_chunks(pages)

                if not chunks:

                    st.error(
                        "Unable to generate document chunks."
                    )

                    st.stop()

                chunk_texts = [
                    chunk["text"]
                    for chunk in chunks
                ]

                index = create_faiss_index(
                    document_hash,
                    chunk_texts,
                    EMBEDDING_MODEL
                )

                st.session_state.document_hash = document_hash

                st.session_state.faiss_index = index

                st.session_state.document_chunks = chunks

                st.session_state.document_name = uploaded_file.name

                st.session_state.total_pages = total_pages

                st.session_state.skipped_pages = skipped_pages

                st.session_state.messages = []

        except Exception as error:

            st.error(
                f"PDF processing failed: {error}"
            )

            st.stop()


# ============================================================
# 16. DOCUMENT INFORMATION
# ============================================================

if st.session_state.faiss_index is not None:

    st.success(
        f"Successfully processed: "
        f"{st.session_state.document_name}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Pages",
        st.session_state.total_pages
    )

    col2.metric(
        "Total Chunks",
        len(st.session_state.document_chunks)
    )

    col3.metric(
        "Skipped Pages",
        st.session_state.skipped_pages
    )

    if st.session_state.skipped_pages:

        st.warning(
            "Some pages were skipped because they "
            "contained no extractable text."
        )

    st.divider()


# ============================================================
# 17. CHAT INTERFACE
# ============================================================

if st.session_state.faiss_index is not None:

    st.subheader("💬 Chat with Your PDF")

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
                    message["id"]
                )

    # Accept user question.
    user_question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if user_question:

        if not api_key:

            st.error(
                "Please provide your Groq API key "
                "in the sidebar."
            )

            st.stop()

        with st.chat_message("user"):

            st.markdown(user_question)

        # Save user question.
        st.session_state.messages.append({

            "role": "user",

            "content": user_question

        })

        try:

            with st.spinner(
                "Searching PDF and generating answer..."
            ):

                model = load_embedding_model(
                    EMBEDDING_MODEL
                )

                # Retrieve relevant chunks.
                retrieved_chunks = retrieve_chunks(
                    user_question,
                    st.session_state.faiss_index,
                    st.session_state.document_chunks,
                    model
                )

                if not retrieved_chunks:

                    raise ValueError(
                        "No relevant chunks retrieved."
                    )

                # Generate answer.
                answer = generate_answer(
                    user_question,
                    retrieved_chunks,
                    st.session_state.messages[:-1],
                    api_key
                )

            response_id = (
                f"answer_{len(st.session_state.messages)}"
            )

            with st.chat_message("assistant"):

                st.markdown(answer)

                display_retrieved_chunks(
                    retrieved_chunks,
                    response_id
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
    "PDF AI Assistant | Built using Streamlit, Groq, "
    "FAISS and Sentence Transformers"
)
