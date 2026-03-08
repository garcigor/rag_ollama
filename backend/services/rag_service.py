from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

import chromadb
from docx import Document as DocxDocument
from fastapi import UploadFile
from pypdf import PdfReader
import requests

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None  # type: ignore[assignment]

from backend.config import Settings
from backend.schemas import ChatMessage, ChatResponse, DocumentInfo, SourceChunk

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    filename: str
    chunk_index: int


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._registry_lock = Lock()
        self._openai_client: OpenAI | None = None  # type: ignore[valid-type]

        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.settings.registry_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.settings.registry_path.exists():
            self.settings.registry_path.write_text("[]", encoding="utf-8")

        self._chroma_client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.settings.chroma_collection, metadata={"hnsw:space": "cosine"}
        )

    async def ingest_file(self, file: UploadFile) -> DocumentInfo:
        if not file.filename:
            raise ValueError("Nome de arquivo ausente no upload.")

        extension = Path(file.filename).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError("Formato nao suportado. Use PDF, DOCX ou TXT.")

        payload = await file.read()
        if not payload:
            raise ValueError("Arquivo vazio.")

        doc_id = str(uuid4())
        stored_name = f"{doc_id}{extension}"
        destination = self.settings.upload_dir / stored_name
        destination.write_bytes(payload)

        text = self._extract_text(destination, extension)
        if not text.strip():
            destination.unlink(missing_ok=True)
            raise ValueError("Nao foi possivel extrair texto util do arquivo.")

        chunks = self._chunk_text(text)
        if not chunks:
            destination.unlink(missing_ok=True)
            raise ValueError("Nenhum chunk valido foi gerado a partir do arquivo.")

        embeddings = self._embed_texts(chunks)

        ids = [f"{doc_id}:{index}" for index, _ in enumerate(chunks)]
        metadatas = [
            {
                "doc_id": doc_id,
                "filename": file.filename,
                "chunk_index": index,
                "stored_name": stored_name,
            }
            for index, _ in enumerate(chunks)
        ]

        try:
            self._collection.add(
                ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas
            )
        except Exception as error:
            raise RuntimeError(
                "Falha ao salvar embeddings no Chroma. Se voce trocou de provedor/modelo "
                "de embeddings, limpe a pasta storage/chroma e o arquivo storage/documents.json."
            ) from error

        document = DocumentInfo(
            doc_id=doc_id,
            filename=file.filename,
            uploaded_at=datetime.now(timezone.utc),
            chunk_count=len(chunks),
        )
        self._register_document(document)
        return document

    def list_documents(self) -> list[DocumentInfo]:
        items = self._load_registry()
        documents = [DocumentInfo(**item) for item in items]
        return sorted(documents, key=lambda item: item.uploaded_at, reverse=True)

    def ask(self, question: str, history: list[ChatMessage]) -> ChatResponse:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Pergunta vazia.")

        retrieved = self._retrieve_chunks(clean_question)
        if not retrieved:
            return ChatResponse(
                answer=(
                    "Nao encontrei informacoes relevantes na base de documentos para "
                    "responder essa pergunta."
                ),
                sources=[],
            )

        context_sections: list[str] = []
        sources: list[SourceChunk] = []
        for idx, chunk in enumerate(retrieved[: self.settings.max_context_chunks], start=1):
            context_sections.append(
                f"[Trecho {idx} | arquivo: {chunk.filename} | chunk: {chunk.chunk_index}]\n"
                f"{chunk.text}"
            )
            sources.append(
                SourceChunk(
                    document_id=chunk.doc_id,
                    filename=chunk.filename,
                    chunk_index=chunk.chunk_index,
                    excerpt=self._short_excerpt(chunk.text),
                )
            )

        context = "\n\n".join(context_sections)
        answer = self._generate_answer(
            question=clean_question, history=history, context=context
        )
        return ChatResponse(answer=answer, sources=sources)

    def _get_openai_client(self) -> OpenAI:
        if OpenAI is None:
            raise RuntimeError(
                "Dependencia openai nao instalada. Execute: pip install openai"
            )
        if not self.settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY nao configurada. Defina a chave no arquivo .env."
            )
        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=self.settings.openai_api_key)
        return self._openai_client

    def _extract_text(self, path: Path, extension: str) -> str:
        if extension == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        if extension == ".docx":
            doc = DocxDocument(path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if extension == ".txt":
            return self._read_txt(path)
        raise ValueError("Formato nao suportado.")

    def _read_txt(self, path: Path) -> str:
        encodings = ("utf-8", "latin-1", "cp1252")
        for encoding in encodings:
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("Arquivo TXT com encoding nao suportado.")

    def _chunk_text(self, text: str) -> list[str]:
        clean = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if not clean:
            return []

        chunk_size = max(200, self.settings.chunk_size)
        overlap = max(0, min(self.settings.chunk_overlap, chunk_size // 2))
        chunks: list[str] = []
        start = 0
        total = len(clean)

        while start < total:
            end = min(total, start + chunk_size)
            chunk = clean[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= total:
                break
            start = end - overlap

        return chunks

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        provider = self.settings.llm_provider.strip().lower()
        if provider == "ollama":
            return self._embed_texts_ollama(texts)
        if provider == "openai":
            return self._embed_texts_openai(texts)
        raise RuntimeError(
            "LLM_PROVIDER invalido. Use 'ollama' ou 'openai' no arquivo .env."
        )

    def _embed_texts_openai(self, texts: list[str]) -> list[list[float]]:
        client = self._get_openai_client()
        embeddings: list[list[float]] = []
        batch_size = 64

        for index in range(0, len(texts), batch_size):
            batch = texts[index : index + batch_size]
            response = client.embeddings.create(
                model=self.settings.openai_embedding_model,
                input=batch,
            )
            embeddings.extend(item.embedding for item in response.data)

        return embeddings

    def _embed_texts_ollama(self, texts: list[str]) -> list[list[float]]:
        url = self.settings.ollama_base_url.rstrip("/")
        timeout = 180
        try:
            response = requests.post(
                f"{url}/api/embed",
                json={
                    "model": self.settings.ollama_embedding_model,
                    "input": texts,
                },
                timeout=timeout,
            )
            if response.status_code == 404:
                return self._embed_texts_ollama_legacy(texts)
            response.raise_for_status()
            payload = response.json()
            vectors = payload.get("embeddings")
            if not isinstance(vectors, list) or not vectors:
                raise RuntimeError("Resposta invalida de embeddings do Ollama.")
            return vectors
        except requests.RequestException as error:
            raise RuntimeError(
                "Falha ao chamar Ollama para embeddings. Verifique se o Ollama esta "
                "rodando em OLLAMA_BASE_URL e se o modelo de embedding foi baixado."
            ) from error

    def _embed_texts_ollama_legacy(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        url = self.settings.ollama_base_url.rstrip("/")
        for text in texts:
            try:
                response = requests.post(
                    f"{url}/api/embeddings",
                    json={"model": self.settings.ollama_embedding_model, "prompt": text},
                    timeout=180,
                )
                response.raise_for_status()
                payload = response.json()
                vector = payload.get("embedding")
                if not isinstance(vector, list) or not vector:
                    raise RuntimeError("Resposta invalida no endpoint legado de embeddings.")
                vectors.append(vector)
            except requests.RequestException as error:
                raise RuntimeError(
                    "Falha ao chamar endpoint legado de embeddings do Ollama."
                ) from error
        return vectors

    def _retrieve_chunks(self, question: str) -> list[RetrievedChunk]:
        available_chunks = self._collection.count()
        if available_chunks == 0:
            return []

        query_vector = self._embed_texts([question])[0]
        requested = min(self.settings.retrieval_k, available_chunks)
        try:
            response = self._collection.query(
                query_embeddings=[query_vector],
                n_results=requested,
                include=["documents", "metadatas"],
            )
        except Exception as error:
            raise RuntimeError(
                "Falha ao consultar Chroma. Se o indice atual foi criado com embeddings "
                "de outro modelo, limpe storage/chroma e reprocese os documentos."
            ) from error

        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for text, metadata in zip(documents, metadatas):
            if not text or not metadata:
                continue
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=str(metadata.get("doc_id", "")),
                    filename=str(metadata.get("filename", "desconhecido")),
                    chunk_index=int(metadata.get("chunk_index", -1)),
                )
            )
        return chunks

    def _generate_answer(
        self, question: str, history: list[ChatMessage], context: str
    ) -> str:
        system_prompt = (
            "Voce e um assistente de base de conhecimento empresarial. "
            "Responda apenas usando as informacoes do contexto recuperado. "
            "Se o contexto nao tiver os dados necessarios, diga isso claramente."
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        clipped_history = history[-self.settings.max_history_messages :]
        for item in clipped_history:
            messages.append({"role": item.role, "content": item.content})

        user_prompt = (
            "Contexto recuperado:\n"
            f"{context}\n\n"
            "Pergunta do usuario:\n"
            f"{question}\n\n"
            "Instrucoes de resposta:\n"
            "1. Responda em portugues.\n"
            "2. Seja objetivo.\n"
            "3. Quando possivel, mencione de qual arquivo veio a informacao."
        )
        messages.append({"role": "user", "content": user_prompt})

        provider = self.settings.llm_provider.strip().lower()
        if provider == "ollama":
            return self._chat_ollama(messages)
        if provider == "openai":
            return self._chat_openai(messages)
        raise RuntimeError(
            "LLM_PROVIDER invalido. Use 'ollama' ou 'openai' no arquivo .env."
        )

    def _chat_openai(self, messages: list[dict[str, str]]) -> str:
        client = self._get_openai_client()
        completion = client.chat.completions.create(
            model=self.settings.openai_chat_model,
            temperature=0.1,
            messages=messages,
        )
        content = completion.choices[0].message.content
        if not content:
            return "Nao foi possivel gerar resposta neste momento."
        return content.strip()

    def _chat_ollama(self, messages: list[dict[str, str]]) -> str:
        url = self.settings.ollama_base_url.rstrip("/")
        try:
            response = requests.post(
                f"{url}/api/chat",
                json={
                    "model": self.settings.ollama_chat_model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=240,
            )
            response.raise_for_status()
            payload = response.json()
            message = payload.get("message") or {}
            content = message.get("content")
            if not content:
                return "Nao foi possivel gerar resposta neste momento."
            return str(content).strip()
        except requests.RequestException as error:
            raise RuntimeError(
                "Falha ao chamar Ollama para chat. Verifique se o Ollama esta ativo "
                "e se o modelo de chat foi baixado."
            ) from error

    def _register_document(self, document: DocumentInfo) -> None:
        with self._registry_lock:
            data = self._load_registry()
            data.append(document.model_dump(mode="json"))
            self._write_registry(data)

    def _load_registry(self) -> list[dict]:
        try:
            raw = self.settings.registry_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
            return []
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _write_registry(self, data: list[dict]) -> None:
        temp = self.settings.registry_path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.settings.registry_path)

    def _short_excerpt(self, text: str, size: int = 220) -> str:
        clean = " ".join(text.split())
        if len(clean) <= size:
            return clean
        return f"{clean[:size].rstrip()}..."
