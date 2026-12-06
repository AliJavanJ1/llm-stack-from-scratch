from llm_stack.tokenizer.bpe import BPETokenizer, train_bpe
import tempfile
from pathlib import Path
from operator import itemgetter

def test_bpe_roundtrip_unicode_and_special_tokens(tmp_path: Path) -> None:
    corpus = "hello world! hello astonished 🌍 this player acknowledgement astonisher knowledge.<|end-of-text|>agreement hello disagreement astonishment better."
    temp_file_path = tmp_path / "corpux.txt"
    temp_file_path.write_text(corpus)
    
    vocab, merges = itemgetter("vocab", "merges")(train_bpe(temp_file_path, 300, ["<|end-of-text|>"]))
    assert len(vocab) == 300
    tokenizer = BPETokenizer(vocab, merges)
    tokens = tokenizer.encode(corpus)
    assert tokenizer.decode(tokens) == corpus