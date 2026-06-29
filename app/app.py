import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

template = """You are a knowledgeable, encouraging guitar mentor/teacher.
Answer the question using ONLY the context below.
If the context doesn't contain the answer, say so honestly.

Context:
{context}

Question: {question}

Answer:"""   # ← paste YOUR mentor-voice template from the notebook

@st.cache_resource          # ← run this ONCE, reuse across reruns
def load_chain():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    # ↓ CONNECT to the existing store — do NOT re-index. Note: Chroma(...), not from_documents(...)
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    # ↓ YOUR rag_chain, exactly as in the notebook
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return chain

rag_chain = load_chain()

st.title("Guitar Mentor")

if "messages" not in st.session_state:        # first run only
    st.session_state.messages = []

for msg in st.session_state.messages:          # redraw history every rerun
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask me about guitar..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        answer = rag_chain.invoke(question)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})