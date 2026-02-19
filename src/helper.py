import pandas as pd
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings


def load_excel_as_documents(file_path: str) -> list[Document]:
    df = pd.read_excel(file_path)

    documents: list[Document] = []
    total_rows = len(df)

    for i in range(total_rows):
        row = df.iloc[i]

        application_name = str(row.get("application_name", ""))
        application_id = str(row.get("application_id", ""))
        aitap_number = str(row.get("aitap_number", ""))
        application_owner = str(row.get("application_owner", ""))
        ui_repo = str(row.get("ui_repo", ""))
        api_repo = str(row.get("api_repo", ""))
        tags = str(row.get("tags", ""))

        content = (
            f"Application Name: {application_name}\n"
            f"Application ID: {application_id}\n"
            f"AITAP Number: {aitap_number}\n"
            f"Owner: {application_owner}\n"
            f"UI Repo: {ui_repo}\n"
            f"API Repo: {api_repo}\n"
            f"Tags: {tags}\n"
        )

        metadata = {
            "row_number": i,
            "application_name": application_name,
            "application_id": application_id,
            "aitap_number": aitap_number,
            "application_owner": application_owner,
            "ui_repo": ui_repo,
            "api_repo": api_repo,
            "tags": tags,
        }

        doc = Document(page_content=content, metadata=metadata)
        documents.append(doc)

    return documents


def build_embeddings() -> OpenAIEmbeddings:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return embeddings
