import streamlit as st
import os
import tempfile

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ------------------------
# CONFIG
# ------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(
    page_title="College Information Chatbot",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 College Information Chatbot")

st.markdown("""
Ask questions about:

✅ Courses

✅ Departments

✅ Admissions

✅ Fees Structure

✅ Placements

✅ Scholarships

✅ Hostel Facilities

✅ Faculty

✅ Events and Clubs
""")

if not api_key:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()

# ------------------------
# EMBEDDING MODEL
# ------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ------------------------
# SESSION STATE
# ------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# ------------------------
# LOAD SAVED VECTOR DB
# ------------------------

if (
    st.session_state.vectorstore is None
    and os.path.exists("faiss_index")
):
    try:
        st.session_state.vectorstore = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )
        st.sidebar.success("Vector Database Loaded")
    except:
        pass

# ------------------------
# SIDEBAR
# ------------------------

with st.sidebar:

    st.header("📄 Upload College PDFs")

    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type="pdf",
        accept_multiple_files=True
    )

    if st.button("Process PDFs"):

        if not uploaded_files:
            st.warning("Upload at least one PDF")
            st.stop()

        documents = []

        with st.spinner("Reading PDFs..."):

            for uploaded_file in uploaded_files:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as tmp_file:

                    tmp_file.write(uploaded_file.read())
                    pdf_path = tmp_file.name

                loader = PyPDFLoader(pdf_path)

                docs = loader.load()

                documents.extend(docs)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        with st.spinner("Creating Knowledge Base..."):

            vectorstore = FAISS.from_documents(
                chunks,
                embeddings
            )

            vectorstore.save_local("faiss_index")

        st.session_state.vectorstore = vectorstore

        st.success(
            f"{len(uploaded_files)} PDF(s) Processed Successfully"
        )

# ------------------------
# DISPLAY CHAT HISTORY
# ------------------------

for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ------------------------
# QUICK QUESTIONS
# ------------------------

st.subheader("Quick Questions")

col1, col2, col3 = st.columns(3)

if col1.button("Courses Offered"):
    st.session_state.quick_question = "What courses are offered by the college?"

if col2.button("Placement Details"):
    st.session_state.quick_question = "Tell me about placement details."

if col3.button("Hostel Facilities"):
    st.session_state.quick_question = "Tell me about hostel facilities."

question = st.chat_input(
    "Ask a question about the college..."
)

if "quick_question" in st.session_state:
    question = st.session_state.quick_question
    del st.session_state.quick_question

# ------------------------
# CHATBOT
# ------------------------

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):

        if st.session_state.vectorstore is None:

            answer = "Please upload and process college PDFs first."

        else:

            retriever = st.session_state.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 8}
            )

            docs = retriever.invoke(question)

            context = ""
            sources = []

            for doc in docs:

                page = doc.metadata.get("page", "Unknown")

                if isinstance(page, int):
                    sources.append(f"Page {page + 1}")
                else:
                    sources.append(f"Page {page}")

                context += f"\n{doc.page_content}\n"

            history = "\n".join([
                f"{msg['role']}: {msg['content']}"
                for msg in st.session_state.messages[-6:]
            ])

            prompt = f"""
You are a Professional College Information Assistant.

Your job is to answer questions only from the uploaded college documents.

Topics include:

- Courses
- Departments
- Admissions
- Eligibility
- Fee Structure
- Scholarships
- Placements
- Hostel Facilities
- Faculty
- Library
- Sports
- Clubs
- Events
- Contact Information

Rules:

1. Use ONLY the context provided.
2. Never make up information.
3. If the answer is not available, reply:
   "I could not find that information in the college documents."
4. Keep answers professional and student-friendly.
5. Mention page references when possible.

Conversation History:
{history}

Context:
{context}

Question:
{question}

Answer:
"""

            llm = ChatGroq(
                model="llama-3.3-70b-versatile",
                temperature=0.1,
                max_tokens=1024
            )

            response = llm.invoke(prompt)

            answer = response.content

            if sources:
                answer += "\n\n**Sources:** "
                answer += ", ".join(
                    sorted(set(sources))
                )

        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )