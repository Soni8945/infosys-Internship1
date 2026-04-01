import os
from dotenv import load_dotenv
load_dotenv()
os.getenv("HF_TOKEN")


from  langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# from sentence_transformers import CrossEncoder

llm = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id='openai/gpt-oss-20b'))

# reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

loader = TextLoader("paracetamol.txt")
docs = loader.load()

text_splitters = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
split_docs = text_splitters.split_documents(docs)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_document(split_docs, embedding_model)
retriever = vectorstore.as_retriever(search_kwargs={"k":3})

query = "what are the key side effects mentioned?"
retrieved_docs = retriever.invoke(query)

pairs = [(query, doc.page_content) for doc in retrieved_docs]
# scores = reranker.predict(pairs)
# ranked = sorted(zip(retrieved_docs, scores), key=lambda x: x[1], reverse=True)
# top_docs = [doc for doc, scores in ranked[:5]]


context = "\n\n".join([doc.page_content for doc in retrieved_docs])

prompt = f"""
    Answer the question using ONLY the context below.
    context: {context} 
    Question: {query}
    """

response = llm.invoke(prompt)
# response = llm.invoke(f"context: {context} \n\nQuestion: What are the key side effects mentioned?")
print(response.content)