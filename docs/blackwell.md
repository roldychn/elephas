# Semantic search on Blackwell

Fieldnote can use the same published encoder for text queries, passages, and image pixels. The packed NVFP4 linear layers read NVIDIA's checkpoint directly. The text reranker processes the text candidates. Image slots retain their multimodal ranking. The small CPU notebook is also usable on machines without CUDA.

| Component | Tested checkpoint |
| --- | --- |
| Image and text embeddings, 2048 dimensions | [NVIDIA Nemotron-3.5-Embed-1B-NVFP4](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4), revision `74be9a95780080480b909a4ee4a1d3a70a63d09f` |
| Text reranking | [NVIDIA Nemotron-3.5-Rerank-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16), revision `3beced21c39e9b7749480654af0a73fa9b343d4d` |

The verified device is a DGX Spark GB10 running Linux arm64, Python 3.12, CUDA 13.0, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130 and Triton 3.6.0. Use a CUDA-enabled PyTorch distribution built for your Blackwell system. The key operator is `torch.nn.functional.scaled_mm` with blockwise FP4 support. Other GPU architectures and software combinations are unverified.

In that environment install the package and the model dependencies:

```sh
python -m pip install . 'transformers==5.6.2' 'accelerate==1.13.0' 'safetensors==0.7.0' 'sentencepiece==0.2.1' numpy
```

Review the model cards, then download the pinned snapshots. Set `HF_HOME` first to keep weights on your model volume. The reranker uses the official checkpoint's model code.

```sh
export FIELDNOTE_EMBED_DIR="$(hf download nvidia/Nemotron-3.5-Embed-1B-NVFP4 --revision 74be9a95780080480b909a4ee4a1d3a70a63d09f)"
export FIELDNOTE_RERANK_DIR="$(hf download nvidia/Nemotron-3.5-Rerank-1B-BF16 --revision 3beced21c39e9b7749480654af0a73fa9b343d4d)"
fieldnote demo --gpu
```

Try **a woman in an orange flight suit** under **Images**. The stored visual vector comes from image pixels. On a personal notebook, `fieldnote index` precomputes missing vectors, and `fieldnote serve --gpu` indexes newly added memories on search. The database preserves original bytes and records the encoder version on each vector. CPU and GPU clients can share a notebook. Model weights are excluded from the repository and wheel.
