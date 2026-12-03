import tiktoken
import os
from tokenizers import Tokenizer

class BPEWrapper:
    def __init__(self, encoding_name_or_path="o200k_base"):
        self.mode = "tiktoken"
        
        # Check if it's a file path
        if encoding_name_or_path.endswith(".json"):
            if not os.path.exists(encoding_name_or_path):
                 raise FileNotFoundError(f"Custom tokenizer file not found: {encoding_name_or_path}")
            self.mode = "custom"
            self.tokenizer = Tokenizer.from_file(encoding_name_or_path)
            self.n_vocab = self.tokenizer.get_vocab_size()
            
            # For custom tokenizer, special tokens are usually inside the vocab
            # We assume standard IDs if not found, but usually they are trained in.
            # Let's try to find them
            vocab = self.tokenizer.get_vocab()
            self.pad_token_id = vocab.get("<PAD>", 0)
            self.bos_token_id = vocab.get("<BOS>", 1)
            self.eos_token_id = vocab.get("<EOS>", 2)
            self.unk_id = vocab.get("<UNK>", 3)
            
            self.vocab_size = self.n_vocab
            
        else:
            # Tiktoken Fallback
            self.mode = "tiktoken"
            self.encoding = tiktoken.get_encoding(encoding_name_or_path)
            self.n_vocab = self.encoding.n_vocab
            
            # Special tokens appended
            base = self.n_vocab
            self.pad_token_id = base + 0
            self.bos_token_id = base + 1
            self.eos_token_id = base + 2
            self.unk_id = None # Tiktoken usually handles UNK as bytes or doesn't have it
            
            self.vocab_size = base + 3
            
            self.id2special = {
                self.pad_token_id: "<PAD>",
                self.bos_token_id: "<BOS>",
                self.eos_token_id: "<EOS>"
            }

    def encode(self, text: str):
        if self.mode == "custom":
            # Tokenizers library returns an Encoding object
            return self.tokenizer.encode(text).ids
        else:
            return self.encoding.encode(text)

    def decode(self, ids: list[int]) -> str:
        if self.mode == "custom":
            return self.tokenizer.decode(ids)
        else:
            # Tiktoken logic with special token handling
            result = []
            chunk = []
            for i in ids:
                if i in self.id2special:
                    if chunk:
                        result.append(self.encoding.decode(chunk))
                        chunk = []
                    result.append(self.id2special[i])
                else:
                    chunk.append(i)
            if chunk:
                result.append(self.encoding.decode(chunk))
            return "".join(result)

    def tokenize_to_ids(self, text: str):
        return self.encode(text)
