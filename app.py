import uuid
import streamlit as st
import chromadb
from google import genai
from pypdf import PdfReader

st.set_page_config(page_title="NexaBot AI", layout="centered")

@st.cache_resource
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_text_from_pdf(uploaded_file, max_pages=15):
    text = ""
    try:
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)
        total_pages = min(len(reader.pages), max_pages)
        for page_number in range(total_pages):
            page_text = reader.pages[page_number].extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception:
        text = ""
    return text.strip()


def extract_text_from_txt(uploaded_file):
    try:
        uploaded_file.seek(0)
        return uploaded_file.read().decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def split_text_into_chunks(text, chunk_size=600, overlap=100, max_chunks=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words) and len(chunks) < max_chunks:
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start = end - overlap
    return chunks


def create_chroma_collection(chunks, metadatas, embedding_model):
    chroma_client = chromadb.Client()
    collection_name = "nexabot_rag_" + str(uuid.uuid4()).replace("-", "_")
    collection = chroma_client.create_collection(name=collection_name)
    embeddings = embedding_model.encode(chunks).tolist()
    ids = [f"chunk_{index}" for index in range(len(chunks))]
    collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)
    return collection


def retrieve_relevant_chunks(question, collection, embedding_model, top_k=4):
    question_embedding = embedding_model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k,
        include=["documents", "metadatas"]
    )
    retrieved_items = []
    if results and "documents" in results and "metadatas" in results:
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])
        if docs and metas:
            for index in range(len(docs[0])):
                retrieved_items.append({
                    "text": docs[0][index],
                    "source": metas[0][index].get("source", "Unknown document")
                })
    return retrieved_items


def build_rag_context(retrieved_items):
    context = ""
    for index, item in enumerate(retrieved_items):
        context += f"Source {index + 1} - {item['source']}:\n{item['text']}\n\n"
    return context.strip()


st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(68, 183, 124, 0.14), transparent 30%),
            radial-gradient(circle at bottom right, rgba(34, 92, 62, 0.16), transparent 28%),
            #08110d;
        color: #f4f7f5;
    }
    .block-container { max-width: 940px; padding-top: 4.2rem; padding-bottom: 5rem; }
    h1 { font-size: 3rem !important; font-weight: 800 !important; letter-spacing: -1px; color: #f5f7f6; text-align: center; margin-bottom: 0.4rem !important; }
    div[data-testid="stCaptionContainer"] { text-align: center; color: #aab7b0; font-size: 1.02rem; margin-bottom: 2.5rem; }
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1813 0%, #0b130f 100%); border-right: 1px solid rgba(75, 171, 117, 0.25); }
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span { color: #f3f6f4; }
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #f6faf7; font-weight: 700; }
    button, [role="button"], div[data-baseweb="select"], div[data-baseweb="select"] *, div[data-testid="stSelectbox"], div[data-testid="stSelectbox"] * { cursor: pointer !important; }
    textarea, textarea *, input, input * { cursor: text !important; }
    div[data-testid="stButton"] button, div[data-testid="stFormSubmitButton"] button {
        border-radius: 11px; border: 1px solid rgba(93, 190, 134, 0.32); background: rgba(18, 35, 27, 0.86);
        color: #f5faf7; font-weight: 600; transition: all 0.18s ease-in-out; min-height: 2.75rem;
    }
    div[data-testid="stButton"] button:hover, div[data-testid="stFormSubmitButton"] button:hover { border-color: #55c987; background: rgba(41, 107, 70, 0.42); color: #ffffff; transform: translateY(-1px); }
    div[data-baseweb="select"] > div { background-color: rgba(8, 17, 13, 0.95); border: 1px solid rgba(93, 190, 134, 0.25); border-radius: 11px; color: #f5faf7; min-height: 2.75rem; }
    div[data-testid="stTextInput"] input { background-color: rgba(21, 37, 30, 0.96) !important; border: 1px solid rgba(93, 190, 134, 0.25) !important; border-radius: 15px !important; color: #f5faf7 !important; min-height: 2.75rem !important; padding-left: 1rem !important; }
    div[data-testid="stFileUploader"] { background: rgba(10, 21, 16, 0.45); border: 1px solid rgba(93, 190, 134, 0.18); border-radius: 14px; padding: 0.7rem; }
    div[data-testid="stChatMessage"] { background: rgba(19, 36, 28, 0.88); border: 1px solid rgba(93, 190, 134, 0.18); border-radius: 16px; padding: 0.75rem 0.9rem; margin-bottom: 1rem; box-shadow: 0 10px 26px rgba(0, 0, 0, 0.15); }
    div[data-testid="stChatMessage"] p { color: #f6faf8; font-size: 1rem; line-height: 1.55; }
    div[data-testid="stChatMessageAvatar"] { display: none !important; }
    div[data-testid="stForm"] { background: rgba(10, 21, 16, 0.72); border: 1px solid rgba(93, 190, 134, 0.18); border-radius: 18px; padding: 1rem; margin-top: 2rem; box-shadow: 0 12px 30px rgba(0, 0, 0, 0.18); }
    hr { border-color: rgba(93, 190, 134, 0.22); margin-top: 1.6rem; margin-bottom: 1.6rem; }
    .suggestion-card { background: rgba(15, 31, 24, 0.86); border: 1px solid rgba(93, 190, 134, 0.22); border-radius: 15px; padding: 1rem; min-height: 110px; box-shadow: 0 10px 25px rgba(0, 0, 0, 0.16); transition: all 0.18s ease-in-out; }
    .suggestion-card:hover { border-color: #55c987; background: rgba(27, 67, 45, 0.46); transform: translateY(-2px); }
    .suggestion-title { color: #f6faf7; font-size: 0.98rem; font-weight: 700; margin-bottom: 0.45rem; }
    .suggestion-text { color: #aab7b0; font-size: 0.86rem; line-height: 1.35; }
    .small-note { color: #9eaaa3; font-size: 0.9rem; text-align: center; margin-top: -1rem; margin-bottom: 2rem; }
    .current-chat-label { color: #68d391; font-size: 0.8rem; font-weight: 700; margin-bottom: 0.2rem; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; visibility: visible !important; }
    [data-testid="collapsedControl"] { display: flex !important; visibility: visible !important; opacity: 1 !important; }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("NexaBot AI")
st.caption("A RAG-based conversational AI chatbot")


def create_new_chat():
    return {
        "title": "New Chat",
        "messages": [{"role": "assistant", "content": "Hi, I am NexaBot AI. How can I help you today?"}]
    }


def make_short_title(text, word_limit=4):
    words = text.strip().split()
    if len(words) == 0:
        return "New Chat"
    short_text = " ".join(words[:word_limit])
    if len(words) > word_limit:
        short_text += "..."
    return short_text


def fill_input(prompt_text):
    st.session_state.pending_input = prompt_text
    st.session_state.input_counter += 1
    st.session_state.api_error = ""


if "conversations" not in st.session_state:
    st.session_state.conversations = [create_new_chat()]
if "current_chat_index" not in st.session_state:
    st.session_state.current_chat_index = 0
if "pending_input" not in st.session_state:
    st.session_state.pending_input = ""
if "input_counter" not in st.session_state:
    st.session_state.input_counter = 0
if "api_error" not in st.session_state:
    st.session_state.api_error = ""
if "rag_collection" not in st.session_state:
    st.session_state.rag_collection = None
if "rag_document_name" not in st.session_state:
    st.session_state.rag_document_name = ""
if "rag_chunks_count" not in st.session_state:
    st.session_state.rag_chunks_count = 0
if st.session_state.current_chat_index >= len(st.session_state.conversations):
    st.session_state.current_chat_index = 0


try:
    api_key = st.secrets["GEMINI_API_KEY"]
    gemini_client = genai.Client(api_key=api_key)
except Exception:
    st.error("Gemini API key not found. Please add it in .streamlit/secrets.toml")
    st.stop()


with st.sidebar:
    if st.button("New Chat", use_container_width=True):
        st.session_state.conversations.append(create_new_chat())
        st.session_state.current_chat_index = len(st.session_state.conversations) - 1
        st.session_state.pending_input = ""
        st.session_state.api_error = ""
        st.session_state.input_counter += 1
        st.rerun()

    mode = st.selectbox("Choose Chat Mode", ["General Assistant", "Study Helper", "Code Helper", "Writing Assistant"])
    response_language = st.selectbox("Response Language", ["English", "French", "Spanish", "Arabic", "Portuguese"])

    st.divider()
    st.subheader("Document RAG")

    uploaded_files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)

    if uploaded_files:
        st.caption("Selected files:")
        for file in uploaded_files:
            st.write(f"- {file.name}")

    if st.button("Process Documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF or TXT file first.")
        else:
            with st.spinner("Processing documents..."):
                all_chunks = []
                all_metadatas = []

                for uploaded_file in uploaded_files:
                    if uploaded_file.name.lower().endswith(".pdf"):
                        document_text = extract_text_from_pdf(uploaded_file)
                    else:
                        document_text = extract_text_from_txt(uploaded_file)

                    if document_text:
                        chunks = split_text_into_chunks(document_text)
                        for chunk in chunks:
                            all_chunks.append(chunk)
                            all_metadatas.append({"source": uploaded_file.name})

                if len(all_chunks) == 0:
                    st.error("Could not extract text from the uploaded documents.")
                else:
                    try:
                        embedding_model = load_embedding_model()
                        collection = create_chroma_collection(all_chunks, all_metadatas, embedding_model)
                        document_names = [file.name for file in uploaded_files]
                        st.session_state.rag_collection = collection
                        st.session_state.rag_document_name = ", ".join(document_names)
                        st.session_state.rag_chunks_count = len(all_chunks)
                        st.success("Documents processed successfully.")
                    except Exception as e:
                        st.error(f"Document processing failed: {e}")

    if st.session_state.rag_collection is not None:
        st.success("Active documents:")
        st.write(st.session_state.rag_document_name)
        st.caption(f"Chunks stored: {st.session_state.rag_chunks_count}")
        if st.button("Clear Documents", use_container_width=True):
            st.session_state.rag_collection = None
            st.session_state.rag_document_name = ""
            st.session_state.rag_chunks_count = 0
            st.session_state.api_error = ""
            st.rerun()

    st.divider()
    st.subheader("Chat History")

    for index, chat in enumerate(st.session_state.conversations):
        title = make_short_title(chat["title"], word_limit=4)
        if index == st.session_state.current_chat_index:
            st.markdown("<div class='current-chat-label'>Current chat</div>", unsafe_allow_html=True)
        if st.button(title, key=f"chat_{index}", use_container_width=True):
            st.session_state.current_chat_index = index
            st.session_state.pending_input = ""
            st.session_state.api_error = ""
            st.session_state.input_counter += 1
            st.rerun()

    st.divider()
    if st.button("Clear Current Chat", use_container_width=True):
        st.session_state.conversations[st.session_state.current_chat_index] = create_new_chat()
        st.session_state.pending_input = ""
        st.session_state.api_error = ""
        st.session_state.input_counter += 1
        st.rerun()


current_chat = st.session_state.conversations[st.session_state.current_chat_index]
current_messages = current_chat["messages"]

system_prompt = f"""
You are NexaBot AI, a helpful and friendly AI chatbot.

Current mode: {mode}
Response language: {response_language}

Rules:
- Always respond in the selected response language.
- Answer clearly and simply.
- Be polite and helpful.
- If the user asks for study help, explain step by step.
- If the user asks for code, provide clean beginner-friendly code.
- If the user asks for writing help, improve the text professionally.
- Do not use unnecessary emojis.
"""


if len(current_messages) == 1:
    st.markdown("<div class='small-note'>Choose a suggestion or start your own conversation below.</div>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown('<div class="suggestion-card"><div class="suggestion-title">Explain a topic</div><div class="suggestion-text">Get a simple explanation of any concept.</div></div>', unsafe_allow_html=True)
        if st.button("Use this", key="suggestion_1", use_container_width=True):
            fill_input("Explain artificial intelligence in simple words.")
            st.rerun()

    with col2:
        st.markdown('<div class="suggestion-card"><div class="suggestion-title">Write something</div><div class="suggestion-text">Create emails, paragraphs, or short content.</div></div>', unsafe_allow_html=True)
        if st.button("Use this", key="suggestion_2", use_container_width=True):
            fill_input("Write a professional email requesting an internship opportunity.")
            st.rerun()

    with col3:
        st.markdown('<div class="suggestion-card"><div class="suggestion-title">Help with code</div><div class="suggestion-text">Debug, explain, or improve simple code.</div></div>', unsafe_allow_html=True)
        if st.button("Use this", key="suggestion_3", use_container_width=True):
            fill_input("Explain Python lists with a simple example.")
            st.rerun()

    with col4:
        st.markdown('<div class="suggestion-card"><div class="suggestion-title">Summarize text</div><div class="suggestion-text">Make long text short and clear.</div></div>', unsafe_allow_html=True)
        if st.button("Use this", key="suggestion_4", use_container_width=True):
            fill_input("Summarize this text in simple words: ")
            st.rerun()


for message in current_messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if st.session_state.api_error:
    st.warning("The selected model did not respond or document retrieval failed. Try another model and press Send again.")
    with st.expander("Technical details"):
        st.write(st.session_state.api_error)

model_labels = ["Flash-Lite", "Flash", "Pro"]
model_map = {
    "Flash-Lite": "gemini-2.5-flash-lite",
    "Flash": "gemini-2.5-flash",
    "Pro": "gemini-2.5-pro"
}

with st.form("chat_form", clear_on_submit=False):
    input_col, model_col, send_col = st.columns([6, 1.6, 1.1])
    with input_col:
        user_input_text = st.text_input(
            "Message",
            value=st.session_state.pending_input,
            placeholder="Type your message here...",
            label_visibility="collapsed",
            key=f"user_input_{st.session_state.input_counter}"
        )
    with model_col:
        selected_model_label = st.selectbox("Model", model_labels, label_visibility="collapsed", key="selected_model_label")
    with send_col:
        submitted = st.form_submit_button("Send", use_container_width=True)

selected_model = model_map[selected_model_label]

if submitted and user_input_text.strip():
    user_input = user_input_text.strip()
    conversation = system_prompt + "\n\n"

    if st.session_state.rag_collection is not None:
        try:
            embedding_model = load_embedding_model()
            relevant_items = retrieve_relevant_chunks(user_input, st.session_state.rag_collection, embedding_model, top_k=4)
            rag_context = build_rag_context(relevant_items)
            conversation += f"""
Uploaded documents:
{st.session_state.rag_document_name}

Use the following retrieved document context when answering.
If the answer is not available in the document context, say that the information was not found in the uploaded documents.
When useful, mention which uploaded document the information came from.

Document Context:
{rag_context}

"""
        except Exception as e:
            st.session_state.pending_input = user_input
            st.session_state.api_error = f"RAG retrieval error: {e}"
            st.session_state.input_counter += 1
            st.rerun()

    conversation += "Conversation:\n"
    for msg in current_messages:
        conversation += f"{msg['role']}: {msg['content']}\n"
    conversation += f"user: {user_input}\n"

    with st.spinner("NexaBot is thinking..."):
        bot_reply = None
        last_error = None
        try:
            response = gemini_client.models.generate_content(model=selected_model, contents=conversation)
            bot_reply = response.text
        except Exception as e:
            last_error = str(e)

    if bot_reply is None:
        st.session_state.pending_input = user_input
        st.session_state.api_error = last_error
        st.session_state.input_counter += 1
        st.rerun()

    st.session_state.pending_input = ""
    st.session_state.api_error = ""
    st.session_state.input_counter += 1
    current_messages.append({"role": "user", "content": user_input})
    current_messages.append({"role": "assistant", "content": bot_reply})

    if current_chat["title"] == "New Chat":
        current_chat["title"] = make_short_title(user_input, word_limit=4)

    st.rerun()
