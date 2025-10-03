import os
from dotenv import load_dotenv
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from documents import DOCUMENTS

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file. Please set it.")

def filter_dances(preferences, documents):
    filtered = documents
    for key, value in preferences.items():
        if value:
            filtered = [doc for doc in filtered if doc["metadata"].get(key) == value]
    return filtered

def create_rag_bot(filtered_docs):
    # Prepare documents for vector store
    docs = []
    for doc in filtered_docs:
        content = f"Title: {doc['title']}\nContent: {doc['content']}"
        docs.append({"page_content": content, "metadata": doc["metadata"]})

    # Split into chunks
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.create_documents(
        [d["page_content"] for d in docs],
        metadatas=[d["metadata"] for d in docs]
    )

    # Embed and create/load vectorstore
    embeddings = OpenAIEmbeddings(openai_api_key=api_key)

    # Use in-memory vectorstore (no save/load here for simplicity)
    vectorstore = FAISS.from_documents(splits, embeddings)

    prompt_template = """Use the following context to answer the question neutrally and informatively.

Context: {context}

Question: {question}

Answer:"""
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.5, openai_api_key=api_key)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    return qa_chain

def query_bot(qa_chain, query):
    result = qa_chain({"query": query})
    sources = [
        doc.metadata.get("region", "Unknown") + " → " +
        doc.page_content.split("\n")[0].replace("Title: ", "")
        for doc in result["source_documents"]
    ]
    return {
        "answer": result["result"].strip(),
        "sources": sources
    }
