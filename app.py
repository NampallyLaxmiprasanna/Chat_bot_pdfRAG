import streamlit as st

from langchain_ollama import ChatOllama, OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

from langchain_qdrant import QdrantVectorStore

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📚"
)

st.title("📚 PDF RAG Chatbot")
st.write("Ask questions from your PDF")

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name="pdf_collection",
    url="http://localhost:6333"
)

llm = ChatOllama(
    model="llama3",
    temperature=0
)

prompt = PromptTemplate(
    template="""
You are a helpful AI assistant.

Answer ONLY from the provided context.

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"]
)

chain = prompt | llm | StrOutputParser()

question = st.text_input(
    "Enter your question"
)

if st.button("Ask"):

    if question:

        docs = vector_store.similarity_search(
            question,
            k=4
        )

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

        answer = chain.invoke(
            {
                "context": context,
                "question": question
            }
        )

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Context"):
            for i, doc in enumerate(docs):
                st.write(f"### Chunk {i+1}")
                st.write(doc.page_content)

    else:
        st.warning("Please enter a question.")