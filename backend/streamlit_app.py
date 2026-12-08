import streamlit as st
from PyPDF2 import PdfReader

from chunking import chunk_text
from embedding_service import generate_embedding
from vector_store import store_embeddings, search_embeddings

from rag_service import (
    generate_answer,
    recommend_products
)

st.set_page_config(
    page_title="E-Commerce AI Assistant",
    page_icon="🛒",
    layout="wide"
)

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "document_filename" not in st.session_state:
    st.session_state.document_filename = None

if "answer" not in st.session_state:
    st.session_state.answer = None



if "recommendation" not in st.session_state:
    st.session_state.recommendation = None

st.title("🛒 E-Commerce AI Assistant")

st.write(
    "AI-powered product search, questions and recommendations "
    "using RAG and Gemini."
)

st.divider()

st.sidebar.title("📄 Product Catalog")

st.sidebar.write(
    "Upload your product catalog PDF to build the AI knowledge base."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Product PDF",
    type=["pdf"]
)

if uploaded_file:

    st.sidebar.success(
        f"Selected: {uploaded_file.name}"
    )

    if st.sidebar.button(
        "⚙️ Process Document",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Processing product catalog..."
            ):

                # ------------------------------------------
                # READ PDF
                # ------------------------------------------

                reader = PdfReader(uploaded_file)

                text = ""

                for page in reader.pages:

                    page_text = page.extract_text()

                    if page_text:
                        text += page_text


                # ------------------------------------------
                # CREATE CHUNKS
                # ------------------------------------------

                chunks = chunk_text(text)


                # ------------------------------------------
                # CREATE EMBEDDINGS
                # ------------------------------------------

                embeddings = []

                for chunk in chunks:

                    embedding = generate_embedding(
                        chunk
                    )

                    embeddings.append(
                        embedding
                    )


                # ------------------------------------------
                # STORE IN CHROMADB
                # ------------------------------------------

                store_embeddings(
                    chunks,
                    embeddings
                )


                # ------------------------------------------
                # UPDATE SESSION STATE
                # ------------------------------------------

                st.session_state.document_uploaded = True

                st.session_state.document_filename = (
                    uploaded_file.name
                )


            st.sidebar.success(
                "✅ Document processed successfully!"
            )


        except Exception as e:

            st.sidebar.error(
                f"❌ Error: {str(e)}"
            )


# ==================================================
# DOCUMENT STATUS
# ==================================================

if st.session_state.document_uploaded:

    st.sidebar.divider()

    st.sidebar.success(
        "🟢 Knowledge Base Ready"
    )

    st.sidebar.info(
        f"📄 {st.session_state.document_filename}"
    )


# ==================================================
# MAIN APPLICATION
# ==================================================

if not st.session_state.document_uploaded:

    st.info(
        "👈 Upload and process a product catalog PDF "
        "from the sidebar to start."
    )

    st.markdown(
        """
        ### What you can do

        💬 **Ask AI**  
        Ask questions about products in your catalog.

        🛍️ **Get Recommendations**  
        Describe your requirement and get suitable products.

        🔎 **RAG Search**  
        Answers are generated using information retrieved
        from your uploaded product catalog.
        """
    )


else:

    # ==================================================
    # MAIN COLUMNS
    # ==================================================

    col1, col2 = st.columns(
        2,
        gap="large"
    )


    # ==================================================
    # ASK AI SECTION
    # ==================================================

    with col1:

        st.header("💬 Ask AI")

        st.caption(
            "Ask anything about the products in your catalog."
        )


        question = st.text_input(
            "Your question",
            placeholder=(
                "Which laptop is best for programming?"
            ),
            key="question_input"
        )


        ask_button = st.button(
            "🤖 Ask AI",
            use_container_width=True
        )


        if ask_button:

            if question.strip():

                try:

                    with st.spinner(
                        "Searching product catalog and generating answer..."
                    ):

                        # ----------------------------------
                        # QUESTION EMBEDDING
                        # ----------------------------------

                        question_embedding = (
                            generate_embedding(
                                question
                            )
                        )


                        # ----------------------------------
                        # RAG SEARCH
                        # ----------------------------------

                        results = search_embeddings(
                            question_embedding,
                            top_k=3
                        )


                        # ----------------------------------
                        # CREATE CONTEXT
                        # ----------------------------------

                        context = "\n\n".join(
                            results["documents"][0]
                        )


                        # ----------------------------------
                        # GEMINI ANSWER
                        # ----------------------------------

                        answer = generate_answer(
                            question,
                            context
                        )


                        st.session_state.answer = answer


                except Exception as e:

                    st.error(
                        f"❌ Error: {str(e)}"
                    )


            else:

                st.warning(
                    "Please enter a question."
                )


        # ----------------------------------------------
        # DISPLAY ANSWER
        # ----------------------------------------------

        if st.session_state.answer:

            st.divider()

            st.subheader(
                "🤖 AI Answer"
            )

            st.success(
                st.session_state.answer
            )


    # --------------------------------------------------
    # RECOMMENDATIONS
    # --------------------------------------------------

    with col2:

        st.header("🛍️ Product Recommendations")

        requirement = st.text_area(
            "What are you looking for?",
            placeholder="Laptop under ₹60,000 for programming"
        )


        if st.button("✨ Recommend Products"):

            if requirement.strip():

                try:

                    with st.spinner(
                        "Finding the best products for you..."
                    ):

                        # Generate requirement embedding
                        requirement_embedding = (
                            generate_embedding(requirement)
                        )


                        # Search relevant products
                        results = search_embeddings(
                            requirement_embedding,
                            top_k=5
                        )


                        # Create context
                        context = "\n\n".join(
                            results["documents"][0]
                        )


                        # Generate recommendation
                        recommendation = recommend_products(
                            requirement
                        )


                    st.subheader("✨ Recommendations")

                    # Display only the recommendation text
                    st.info(
                        recommendation
                    )


                except Exception as e:

                    st.error(
                        f"❌ Error: {str(e)}"
                    )


            else:

                st.warning(
                    "Please enter your product requirement."
                )










# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "E-Commerce AI Assistant • GenAI + RAG + ChromaDB + Streamlit"
)

