from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableBranch,RunnableParallel,RunnableLambda,RunnablePassthrough
from langchain_community.vectorstores import FAISS

script_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=script_dir / "env.env")

model=ChatGroq(
    model="openai/gpt-oss-120b"
)

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

pdf='E:\Personal Project\dl-curriculum.pdf'

loader=PyPDFLoader(pdf)

source=loader.load()

splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

chunks=splitter.split_documents(source)
parser=StrOutputParser()

vector_store = FAISS.from_documents(chunks, embedding_model)

retriver=vector_store.as_retriever(search_type='similarity',search_kwargs={'k':2})


prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)
def format(retriver):
    context='\n\n'.join(doc.page_content for doc in retriver)
    return context

parallel=RunnableParallel({
    'context':retriver | RunnableLambda(format),
    'question': RunnablePassthrough()
})

chain=parallel | prompt | model | parser

user_input='What is neural network'

result=chain.invoke(user_input)

print(result)

