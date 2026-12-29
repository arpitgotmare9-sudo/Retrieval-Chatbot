
import streamlit as st
from backend import create_chain, response

st.title('PDF Summarizer 📄')

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload Your PDF",
    type=['pdf']
)

if uploaded_file is None:

    st.text('The file is not uploaded')

else:

    st.success("PDF uploaded successfully!")

    # Process PDF
    if st.button("Process PDF"):

        with st.spinner("Processing PDF..."):

            st.session_state.chain = create_chain(uploaded_file)

        st.success("PDF processed successfully!")

    # Ask questions after processing
    if 'chain' in st.session_state:

        question = st.text_input("Ask a question about your PDF")

        if st.button("Submit") and question:

            with st.spinner("Generating answer..."):

                result = response(
                    st.session_state.chain,
                    question
                )

            st.write(result)
