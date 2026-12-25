"""Persistent ChromaDB client and collection lifecycle manager."""

from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from app.core.config import Settings
from app.core.exceptions import VectorStoreInitializationError
from app.core.logging import get_logger
from app.vector_store.schemas import VectorStoreConfig

logger = get_logger(__name__)


class ChromaClientManager:
    """Manages a single PersistentClient and idempotent collection initialization."""

    def __init__(
        self,
        *,
        config: VectorStoreConfig | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._config = config or VectorStoreConfig.from_settings(settings)
        self._client: ClientAPI | None = None
        self._collection: Collection | None = None

    @property
    def config(self) -> VectorStoreConfig:
        """Return the active VectorStoreConfig."""
        return self._config

    def get_client(self) -> ClientAPI:
        """Return the cached PersistentClient, creating the storage directory if needed."""
        if self._client is not None:
            return self._client

        persist_dir = self._config.persist_directory.resolve()
        try:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        except Exception as exc:
            logger.error(
                "Failed to initialize ChromaDB PersistentClient (%s).",
                exc.__class__.__name__,
            )
            raise VectorStoreInitializationError(
                "Failed to initialize persistent vector store."
            ) from exc

        return self._client

    def _validate_collection_metadata(self, collection: Collection) -> None:
        """Verify an existing collection's distance metric and embedding config match."""
        meta: dict[str, Any] = collection.metadata or {}
        existing_space = meta.get("hnsw:space")
        existing_model = meta.get("embedding_model")
        existing_dims = meta.get("embedding_dimensions")

        if existing_space is not None and existing_space != self._config.distance_metric:
            raise VectorStoreInitializationError(
                f"ChromaDB collection '{self._config.collection_name}' distance metric "
                f"mismatch: expected {self._config.distance_metric!r}, got {existing_space!r}."
            )
        if existing_model is not None and existing_model != self._config.embedding_model:
            raise VectorStoreInitializationError(
                f"ChromaDB collection '{self._config.collection_name}' embedding_model "
                f"mismatch: expected {self._config.embedding_model!r}, got {existing_model!r}."
            )
        if existing_dims is not None and int(existing_dims) != self._config.embedding_dimensions:
            raise VectorStoreInitializationError(
                f"ChromaDB collection '{self._config.collection_name}' dimensions "
                f"mismatch: expected {self._config.embedding_dimensions}, got {existing_dims}."
            )

    def get_or_create_collection(self) -> Collection:
        """Idempotently initialize and validate the shared ChromaDB collection."""
        if self._collection is not None:
            return self._collection

        client = self.get_client()
        expected_metadata: dict[str, Any] = {
            "hnsw:space": self._config.distance_metric,
            "embedding_model": self._config.embedding_model,
            "embedding_dimensions": self._config.embedding_dimensions,
            "embedding_task_type": self._config.embedding_task_type,
        }

        try:
            # Explicitly disable ChromaDB's default embedding function (external vectors only)
            collection = client.get_or_create_collection(
                name=self._config.collection_name,
                metadata=expected_metadata,
                embedding_function=None,
            )
        except Exception as exc:
            logger.error(
                "Failed to get or create ChromaDB collection '%s' (%s).",
                self._config.collection_name,
                exc.__class__.__name__,
            )
            raise VectorStoreInitializationError(
                f"Failed to initialize vector collection '{self._config.collection_name}'."
            ) from exc

        self._validate_collection_metadata(collection)
        self._collection = collection
        logger.info(
            "Initialized ChromaDB collection=%s (dims=%d, metric=%s)",
            self._config.collection_name,
            self._config.embedding_dimensions,
            self._config.distance_metric,
        )
        return collection

    def close(self) -> None:
        """Release cached client/collection handles and clear Chroma's system cache."""
        if self._client is not None:
            from chromadb.api.shared_system_client import SharedSystemClient

            system = getattr(self._client, "_system", None)
            if system is not None and hasattr(system, "stop"):
                try:
                    system.stop()
                except Exception:
                    pass
            SharedSystemClient.clear_system_cache()
        self._collection = None
        self._client = None
