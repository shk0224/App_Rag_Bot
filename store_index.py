import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS

from src.helper import load_excel_as_documents, build_embeddings

load_dotenv()

EXCEL_PATH = "data/sample_app_catalog.xlsx"
INDEX_DIR = "vectorstore/app_catalog_faiss"


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    has_key = (api_key is not None) and (api_key.strip() != "")
    if has_key is False:
        raise ValueError("OPENAI_API_KEY is missing. Create a .env file and set OPENAI_API_KEY.")

    documents = load_excel_as_documents(EXCEL_PATH)
    embeddings = build_embeddings()

    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(INDEX_DIR)

    print(f"✅ Vector store created at: {INDEX_DIR}")
    print("➡️ Next: run `python app.py`")


if __name__ == "__main__":
    main()
