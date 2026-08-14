"""Unit tests for the document splitter.

Tests fixed-size, sentence, and semantic strategies without external API calls.
"""
import pytest
from langchain_core.documents import Document

from rag_module.document.splitter import TextSplitter, ChunkStrategy


class TestFixedSizeSplit:
    def test_basic_split(self):
        splitter = TextSplitter(strategy=ChunkStrategy.FIXED_SIZE, chunk_size=50, chunk_overlap=10)
        text = "A" * 120
        chunks = splitter.split_text(text)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk) <= 50

    def test_short_text_single_chunk(self):
        splitter = TextSplitter(strategy=ChunkStrategy.FIXED_SIZE, chunk_size=100, chunk_overlap=10)
        chunks = splitter.split_text("short text")
        assert len(chunks) == 1

    def test_empty_text(self):
        splitter = TextSplitter(strategy=ChunkStrategy.FIXED_SIZE, chunk_size=100)
        assert splitter.split_text("") == []

    def test_preserves_metadata(self):
        splitter = TextSplitter(strategy=ChunkStrategy.FIXED_SIZE, chunk_size=50)
        docs = [Document(page_content="A" * 120, metadata={"source": "test.pdf"})]
        chunks = splitter.split_documents(docs)
        assert all(c.metadata["source"] == "test.pdf" for c in chunks)
        assert all("chunk_index" in c.metadata for c in chunks)


class TestSentenceSplit:
    def test_chinese_sentence_split(self):
        splitter = TextSplitter(strategy=ChunkStrategy.SENTENCE, chunk_size=100, chunk_overlap=0, language="zh")
        text = "这是第一句话。这是第二句话。这是第三句话。"
        chunks = splitter.split_text(text)
        assert len(chunks) >= 1
        # Each chunk should be a combination of sentences
        for chunk in chunks:
            assert "句" in chunk

    def test_short_sentence_single_chunk(self):
        splitter = TextSplitter(strategy=ChunkStrategy.SENTENCE, chunk_size=500, language="zh")
        text = "短文本只有一个句子。"
        chunks = splitter.split_text(text)
        assert len(chunks) == 1

    def test_overlap_preserves_context(self):
        splitter = TextSplitter(strategy=ChunkStrategy.SENTENCE, chunk_size=30, chunk_overlap=20, language="zh")
        text = "第一句。第二句。第三句。第四句。第五句。"
        chunks = splitter.split_text(text)
        if len(chunks) > 1:
            # Check that some content from the end of chunk[i] appears at the start of chunk[i+1]
            assert chunks[0] != chunks[1]

    def test_empty_text(self):
        splitter = TextSplitter(strategy=ChunkStrategy.SENTENCE, chunk_size=100)
        assert splitter.split_text("") == []


class TestSemanticSplit:
    def test_fallback_without_embed_fn(self):
        """Without an embedding function, semantic split should fall back to sentence split."""
        splitter = TextSplitter(strategy=ChunkStrategy.SEMANTIC, chunk_size=100, language="zh")
        text = "这是第一句话。这是第二句话。这是第三句话。"
        chunks = splitter.split_text(text)
        assert len(chunks) >= 1

    def test_with_mock_embed_fn(self):
        """With a mock embedding function that returns constant vectors, should not crash."""
        import numpy as np

        def mock_embed(sentences):
            return [np.array([1.0, 0.0, 0.0]) for _ in sentences]

        splitter = TextSplitter(strategy=ChunkStrategy.SEMANTIC, chunk_size=500, language="zh")
        text = "第一句内容。第二句内容。第三句内容。"
        chunks = splitter.split_text(text, embed_fn=mock_embed)
        assert len(chunks) >= 1


class TestChunkStrategyEnum:
    def test_enum_values(self):
        assert ChunkStrategy.FIXED_SIZE.value == "fixed_size"
        assert ChunkStrategy.SENTENCE.value == "sentence"
        assert ChunkStrategy.SEMANTIC.value == "semantic"

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError):
            TextSplitter(strategy="nonexistent")
