import os
from dotenv import load_dotenv
from flask import Flask, render_template, request

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from src.helper import build_embeddings
from src.prompt import SYSTEM_PROMPT

load_dotenv()

app = Flask(__name__)

INDEX_DIR = "vectorstore/app_catalog_faiss"
TOP_K = 4


def build_rag_chain():
    api_key = os.getenv("OPENAI_API_KEY")
    has_key = (api_key is not None) and (api_key.strip() != "")
    if has_key is False:
        raise ValueError("OPENAI_API_KEY is missing. Create a .env file and set OPENAI_API_KEY.")

    embeddings = build_embeddings()

    vectorstore = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )

    llm = ChatOpenAI(model="gpt-4o-mini")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Question: {input}\n\nCONTEXT:\n{context}"),
        ]
    )

    doc_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, doc_chain)

    return rag_chain


RAG_CHAIN = build_rag_chain()


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():
    user_message = request.form.get("msg", "").strip()
    if user_message == "":
        return "Please type a question."

    result = RAG_CHAIN.invoke({"input": user_message})
    answer = result.get("answer", "").strip()

    if answer == "":
        answer = "I couldn't find that information in the dataset."

    return answer


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
