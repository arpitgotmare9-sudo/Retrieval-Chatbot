
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_community.vectorstores import FAISS
import tempfile
import os

# Load environment variables
script_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=script_dir / "env.env")

# LLM
model = ChatGroq(
    model="openai/gpt-oss-120b"
)

# Embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

parser = StrOutputParser()

# Prompt
prompt = PromptTemplate(
    template="""
    You are a helpful assistant.
    Answer ONLY from the provided PDF context.
    If the context is insufficient, just say you don't know.

    Context: {context}
    Question: {question}
    """,
    input_variables=['context', 'question']
)


# Format retrieved documents
def format_docs(retrieved_docs):
    context = '\n\n'.join(
        doc.page_content for doc in retrieved_docs
    )
    return context


# Create RAG chain from uploaded PDF
def create_chain(uploaded_file):

    # Save PDF temporarily
    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    )

    temp_file.write(uploaded_file.getvalue())
    temp_file.close()

    # Load PDF
    loader = PyPDFLoader(temp_file.name)
    documents = loader.load()

    os.unlink(temp_file.name)

    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    # Create vector store
    vector_store = FAISS.from_documents(
        chunks,
        embedding_model
    )

    # Create retriever
    retriever = vector_store.as_retriever(
        search_type='similarity',
        search_kwargs={'k': 2}
    )

    # Create RAG pipeline
    parallel = RunnableParallel({
        'context': retriever | RunnableLambda(format_docs),
        'question': RunnablePassthrough()
    })

    chain = parallel | prompt | model | parser

    return chain


# Generate response
def response(chain, question):

    result = chain.invoke(question)

    return result
