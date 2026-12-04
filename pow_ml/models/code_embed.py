"""Local code embeddings with microsoft/unixcoder-base (open weights, run on this machine; no external API)."""

import numpy as np

MODEL_NAME = "microsoft/unixcoder-base"
MAX_TOKENS = 512
WIDTH = 768


class UniXcoderEncoder:
    """Mean-pooled, L2-normalised UniXcoder embeddings. The weights download once into the Hugging Face cache."""

    def __init__(self, model_name: str = MODEL_NAME, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        self._model.eval()
        self._batch_size = batch_size

    def __call__(self, texts: list[str]) -> np.ndarray:
        out: list[np.ndarray] = []
        with self._torch.no_grad():
            for start in range(0, len(texts), self._batch_size):
                batch = self._tokenizer(
                    texts[start : start + self._batch_size],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                )
                hidden = self._model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                pooled = self._torch.nn.functional.normalize(pooled, dim=-1)
                out.append(pooled.cpu().numpy())
        return np.vstack(out)
