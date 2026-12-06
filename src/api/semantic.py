import os
import numpy as np


class ONNXMiniLMEncoder:
    """
    Lightweight CPU text encoder for 'sentence-transformers/all-MiniLM-L6-v2'
    using ONNX Runtime + HuggingFace tokenizers (no PyTorch dependency).
    """

    def __init__(
        self,
        repo_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        onnx_filename: str = "onnx/model.onnx",
        cache_dir: str | None = None,
    ):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        model_path = hf_hub_download(
            repo_id=repo_id, filename=onnx_filename, cache_dir=cache_dir
        )
        tokenizer_path = hf_hub_download(
            repo_id=repo_id, filename="tokenizer.json", cache_dir=cache_dir
        )

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = int(os.getenv("OMP_NUM_THREADS", "2"))
        sess_options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode(
        self,
        sentences: str | list[str],
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        """
        Encodes a single query string or list of strings into 384-d embeddings.
        """
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)

        encoded = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        ort_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            ort_inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        token_embeddings = self.session.run(None, ort_inputs)[0]

        # Mean pooling with attention mask
        mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=1)
        sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
        embeddings = (sum_embeddings / sum_mask).astype(np.float32)

        if normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, a_min=1e-10, a_max=None)

        return embeddings[0] if single else embeddings
