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

pdf='E:\Personal Project\dl-curriculum.pdf'

loader=PyPDFLoader(pdf)

response=loader.load()

prompt=PromptTemplate(
    template="""
    
""",
input_variables=['topic']

)

parser=StrOutputParser()

chain=prompt | model | parser

result=chain.invoke({'topic':'football'})

#print(result)

print(response[0].page_content)