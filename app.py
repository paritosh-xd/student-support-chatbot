import os
import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

st.set_page_config(page_title="Student Support Chatbot", page_icon="🎓")
st.title("🎓 Student Support AI Assistant")
st.caption("Ask questions regarding college guidelines, attendance, fees, and facilities.")

# Sidebar Configuration
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter Gemini API Key", type="password")
    st.markdown("[Get a free Gemini API Key](https://aistudio.google.com/)")

if not api_key:
    st.info("Please enter your Gemini API key in the sidebar to start chatting.", icon="🔑")
    st.stop()

# Clean API Key
clean_api_key = api_key.strip()
os.environ["GOOGLE_API_KEY"] = clean_api_key

@st.cache_resource
def build_vector_store():
    loader = TextLoader("college_faq.txt")
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

try:
    vectorstore = build_vector_store()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Pass API key explicitly to prevent OAuth authentication fallback
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash", 
        google_api_key=clean_api_key, 
        temperature=0.2
    )

    prompt_template = """
    You are an AI assistant for a college student support desk. 
    Use the following retrieved context to answer the question accurately and concisely. 
    If the answer is not contained in the context, politely inform the user to contact the college administration office.

    Context:
    {context}

    Question:
    {question}
    """

    prompt = ChatPromptTemplate.from_template(prompt_template)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_query := st.chat_input("How can I help you today?"):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Checking knowledge base..."):
                answer = rag_chain.invoke(user_query)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

except Exception as e:
    st.error(f"Error initializing system: {e}")