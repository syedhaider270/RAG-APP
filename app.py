import os
import hashlib
import numpy as np
import streamlit as st

# Configure Streamlit before displaying any messages.
st.set_page_config(
    page_title="PDF AI Assistant | RAG",
    page_icon="📚",
    layout="wide"
)

# Safely import PDF reader.
try:
    from pypdf import PdfReader

except ModuleNotFoundError:
    st.error(
        "PDF processing dependency is missing. "
        "Please check requirements.txt in your GitHub repository."
    )

    st.code("pypdf==5.9.0")
    st.stop()

# Other application dependencies.
from sentence_transformers import SentenceTransformer
from groq import Groq
import faiss
