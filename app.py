from langchain_chroma import vectorstores
import streamlit as st
import os
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

st.title("Conversational RAG with PDF Uploads and Chat History")
st.write("Upload PDF and chat with their content")

api_key = st.text_input("Please enter your GROQ API key", type="password")

if api_key:
    llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")

    session_id = st.text_input("Session ID", value="default_session")

    if 'store' not in st.session_state:
        st.session_state.store = {}

    uploaded_files = st.file_uploader("Choose a PDF file", type="pdf", accept_multiple_files=True)    

    if uploaded_files:
        documents = []
        for uploaded_file in uploaded_files:
            temppdf = f"./temp_{uploaded_file.name}"
            with open(temppdf, "wb") as file:
                file.write(uploaded_file.getvalue())
                file_name = uploaded_file.name

            loader = PyPDFLoader(temppdf)
            documents.extend(loader.load())


        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
        splits = text_splitter.split_documents(documents)
        vector_store = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vector_store.as_retriever()

        contextualize_q_system_prompt = """Given a chat history and a follow up question, rephrase the follow up question to be a self-contained question that can be answered without the chat history. Only use the chat history to understand context not the actual content. Do not answer the question, just reformulate it. If the question is unrelated to the chat history, return the original question."""

        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}")
            ]
        )

        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

        response_system_prompt = """You are an assistant who answers questions based on the context provided. Add some relevant anwser from your end if required. If you don't know the answer say you don't know (when the question is totally out of provided context). Use five lines sentences maximum to keep the answer concise. 
        \n\n

        {context}    
        """

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", response_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        
        def get_session_history(session:str) -> BaseChatMessageHistory:
            if session_id in st.session_state.store:
                return st.session_state.store[session_id]
            else:
                st.session_state.store[session_id] = ChatMessageHistory()
                return st.session_state.store[session_id]        

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        user_input = st.text_area("Your Question")
        if user_input:
            session_history = get_session_history(session_id)

            response = conversational_rag_chain.invoke({"input": user_input}, config={
                "configurable": {"session_id": session_id}
            })

            st.write("Store:", st.session_state.store)
            st.write("Assistant:", response["answer"])
            st.write("Chat History:", session_history.messages)

    else:
        st.warning("Please upload a PDF file")

else:
    st.warning("Please enter the GROQ API key")
