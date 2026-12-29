import streamlit as st
from backend import response

st.title('Pdf Summerizer')

uploaded_file=st.file_uploader(
    "Upload Your pdf",
    type=['pdf']
)

if uploaded_file is None:
    st.text('THe file is not uploaded')
else:
    result=response('What is neural network')
    print(result)

