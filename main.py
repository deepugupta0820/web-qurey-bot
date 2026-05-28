import os
import time
import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="News Research Tool", page_icon="📈", layout="wide")
st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")

FAISS_INDEX_PATH = "faiss_index"   # folder, not a .pkl file

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,                      # deterministic – no creative drift
    max_tokens=1024,                    # room for detailed answers
    api_key=os.getenv("GROQ_API_KEY"),
)

# ─── Custom RAG prompt ─────────────
RAG_PROMPT_TEMPLATE = """
You are an expert news analyst. Use ONLY the provided context to answer the question.
Rules:
- If the answer is not in the context, say "I don't have enough information from the provided articles to answer this."
- Never fabricate facts, names, numbers, or dates.
- Be concise and precise. Cite the source URL after each key claim.
- If multiple sources disagree, mention the conflict.

Context:
{summaries}

Question: {question}

Answer:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["summaries", "question"],
)

# ─── Sidebar: number of URLs ───────────────────────────────────────────────────
num_urls = st.sidebar.number_input(
    "How many URLs do you want to process?",
    min_value=1, max_value=10, value=3, step=1,
)

urls = []
for i in range(int(num_urls)):
    url = st.sidebar.text_input(f"URL {i+1}", key=f"url_{i}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

# ─── Processing pipeline ───────────────────────────────────────────────────────
if process_url_clicked:
    valid_urls = [u.strip() for u in urls if u.strip()]

    if not valid_urls:
        st.sidebar.error("Please enter at least one valid URL.")
    else:
        progress = st.progress(0, text="Starting…")

        # 1. Load documents
        progress.progress(10, text="Loading articles from URLs…")
        loader = WebBaseLoader(valid_urls)
        loader.requests_kwargs = {"timeout": 15}
        try:
            data = loader.load()
        except Exception as e:
            st.error(f"Failed to load one or more URLs: {e}")
            st.stop()

        if not data:
            st.error("No content could be extracted from the provided URLs.")
            st.stop()

        # 2. Clean & tag each doc with its source URL
        for doc in data:
            # Remove excessive whitespace
            doc.page_content = " ".join(doc.page_content.split())

        # 3. Split with overlap to preserve cross-boundary context
        progress.progress(35, text="Splitting text into chunks…")
        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", ", ", " "],
            chunk_size=800,       # smaller chunks → more precise retrieval
            chunk_overlap=200,    # overlap prevents losing context at boundaries
            length_function=len,
        )
        docs = text_splitter.split_documents(data)

        if not docs:
            st.error("Text splitting produced no chunks. Check your URLs.")
            st.stop()

        # 4. Embeddings
        progress.progress(55, text="Building embeddings (this may take a moment)…")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},  # cosine similarity
        )

        # 5. Build FAISS vector store and persist natively (no pickle)
        progress.progress(80, text="Building FAISS vector store…")
        vectorstore = FAISS.from_documents(docs, embeddings)
        vectorstore.save_local(FAISS_INDEX_PATH)

        progress.progress(100, text="Done!")
        time.sleep(0.5)
        progress.empty()
        st.success(f"✅ Processed {len(valid_urls)} URL(s) → {len(docs)} chunks indexed.")

# ─── Query interface ───────────────────────────────────────────────────────────
st.divider()
query = st.text_input("🔍 Ask a question about the articles:", placeholder="e.g. What are the key takeaways from these articles?")

if query:
    query = query.strip()
    if not query:
        st.warning("Please enter a non-empty question.")
    elif not os.path.exists(FAISS_INDEX_PATH):
        st.warning("⚠️ No indexed data found. Please process URLs first.")
    else:
        with st.spinner("Searching and generating answer…"):
            # Load embeddings & vector store
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-mpnet-base-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            vectorstore = FAISS.load_local(
                FAISS_INDEX_PATH,
                embeddings,
                allow_dangerous_deserialization=True,
            )

            # MMR retriever: fetches diverse, relevant chunks (reduces redundancy)
            retriever = vectorstore.as_retriever(
                search_type="mmr",        # Maximal Marginal Relevance
                search_kwargs={
                    "k": 6,               # return top-6 chunks
                    "fetch_k": 20,        # consider top-20 before MMR re-ranking
                    "lambda_mult": 0.7,   # 0=max diversity, 1=max relevance
                },
            )

            # Build chain with custom prompt
            chain = RetrievalQAWithSourcesChain.from_llm(
                llm=llm,
                retriever=retriever,
                return_source_documents=True,
                verbose=False,
            )

            try:
                result = chain({"question": query}, return_only_outputs=True)
            except Exception as e:
                st.error(f"Error generating answer: {e}")
                st.stop()

        # ── Display answer ──
        st.header("Answer")
        st.write(result.get("answer", "No answer generated."))

        # ── Display sources ──
        sources_str = result.get("sources", "").strip()
        source_docs = result.get("source_documents", [])

        if sources_str or source_docs:
            st.subheader("Sources")
            displayed = set()

            # Prefer structured source_documents for richer display
            if source_docs:
                for doc in source_docs:
                    src = doc.metadata.get("source", "Unknown")
                    if src not in displayed:
                        displayed.add(src)
                        st.markdown(f"- [{src}]({src})")
            elif sources_str:
                for s in sources_str.split("\n"):
                    if s.strip() and s.strip() not in displayed:
                        displayed.add(s.strip())
                        st.markdown(f"- [{s.strip()}]({s.strip()})")

        # ── Show retrieved chunks (expandable) for transparency ──
        if source_docs:
            with st.expander("📄 Retrieved context chunks (for transparency)"):
                for i, doc in enumerate(source_docs, 1):
                    st.markdown(f"**Chunk {i}** — `{doc.metadata.get('source', 'unknown')}`")
                    st.caption(doc.page_content[:500] + ("…" if len(doc.page_content) > 500 else ""))
                    st.divider()