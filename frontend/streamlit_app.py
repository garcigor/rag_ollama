from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
API_TIMEOUT = 90

st.set_page_config(page_title="AI Knowledge Base Chatbot", layout="wide")
st.title("AI Knowledge Base Chatbot")
st.caption("Envie documentos (PDF, DOCX, TXT), indexe no vetor e pergunte usando RAG.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:300]}"
    detail = payload.get("detail")
    if detail:
        return str(detail)
    return f"HTTP {response.status_code}"


def fetch_documents() -> list[dict[str, Any]]:
    try:
        response = requests.get(f"{BACKEND_URL}/api/documents", timeout=API_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        st.error(f"Nao foi possivel carregar documentos: {error}")
        return []


def upload_document(
    file_bytes: bytes, filename: str, mime_type: str
) -> dict[str, Any] | None:
    files = {"file": (filename, file_bytes, mime_type or "application/octet-stream")}
    try:
        response = requests.post(
            f"{BACKEND_URL}/api/documents/upload", files=files, timeout=API_TIMEOUT
        )
        response.raise_for_status()
        return response.json()
    except requests.HTTPError:
        st.error(f"Falha no upload: {error_detail(response)}")
    except requests.RequestException as error:
        st.error(f"Falha no upload: {error}")
    return None


def ask_question(question: str, history: list[dict[str, str]]) -> dict[str, Any] | None:
    payload = {"question": question, "history": history}
    try:
        response = requests.post(
            f"{BACKEND_URL}/api/chat", json=payload, timeout=API_TIMEOUT
        )
        response.raise_for_status()
        return response.json()
    except requests.HTTPError:
        st.error(f"Falha no chat: {error_detail(response)}")
    except requests.RequestException as error:
        st.error(f"Falha no chat: {error}")
    return None


with st.sidebar:
    st.subheader("Documentos")
    uploaded = st.file_uploader("Upload", type=["pdf", "docx", "txt"])

    if st.button("Processar documento", use_container_width=True, disabled=uploaded is None):
        result = upload_document(uploaded.getvalue(), uploaded.name, uploaded.type or "")
        if result:
            st.success(
                f"Arquivo processado: {result['filename']} ({result['chunk_count']} chunks)"
            )

    if st.button("Atualizar lista", use_container_width=True):
        st.rerun()

    docs = fetch_documents()
    if docs:
        st.markdown("### Base carregada")
        for doc in docs:
            st.write(f"- {doc['filename']} ({doc['chunk_count']} chunks)")
    else:
        st.info("Nenhum documento indexado ainda.")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Fontes utilizadas"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['filename']}** (chunk {source['chunk_index']})\n\n"
                        f"{source['excerpt']}"
                    )

prompt = st.chat_input("Faca uma pergunta sobre os documentos...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history_payload = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages[:-1]
        if item["role"] in {"user", "assistant"}
    ]

    with st.chat_message("assistant"):
        with st.spinner("Buscando contexto e gerando resposta..."):
            result = ask_question(prompt, history_payload)

        if result:
            answer = result.get("answer", "Nao foi possivel gerar resposta.")
            sources = result.get("sources", [])
            st.markdown(answer)

            if sources:
                with st.expander("Fontes utilizadas"):
                    for source in sources:
                        st.markdown(
                            f"**{source['filename']}** (chunk {source['chunk_index']})\n\n"
                            f"{source['excerpt']}"
                        )

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
