from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

script_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=script_dir / "env.env")


model=ChatGroq(
    model="openai/gpt-oss-120b"
)

loader=PyPDFLoader()

prompt=PromptTemplate(
    template="""
    Give me the summerization of the topic ->{topic} in 500 words
""",
input_variables=['topic']

)

parser=StrOutputParser()

chain=prompt | model | parser

result=chain.invoke({'topic':'football'})

print(result)