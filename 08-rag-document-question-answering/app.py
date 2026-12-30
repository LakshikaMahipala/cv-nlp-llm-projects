"""Gradio app: upload documents (PDF / TXT / MD) and ask questions about them.

By default it indexes the README files of this repository, so you can try
questions like "Which project uses LoRA?" straight away.

python app.py                       # index the repo READMEs
python app.py --folder my_docs/     # index your own folder
"""
import argparse
import os

import gradio as gr

from rag.chunking import chunk_text, load_file
from rag.generator import Generator
from rag.pipeline import RAGPipeline
from rag.retrievers import CrossEncoderReranker, sentence_transformer_embedder

ap = argparse.ArgumentParser()
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--folder", default=None, help="folder of .md/.txt/.pdf files (default: this repo's READMEs)")
ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--no-rerank", action="store_true")
ap.add_argument("--share", action="store_true")
a = ap.parse_args()

embed = sentence_transformer_embedder()
generator = Generator(a.llm)
reranker = None if a.no_rerank else CrossEncoderReranker()
folder, patterns = (a.folder, ("*.md", "*.txt", "*.pdf")) if a.folder else (REPO_ROOT, ("README.md",))
state = {"rag": RAGPipeline.from_folder(folder, patterns=patterns, embed=embed, generator=generator, reranker=reranker)}


def index_files(files):
    chunks = []
    for f in files or []:
        chunks += chunk_text(load_file(f.name if hasattr(f, "name") else f), os.path.basename(str(f)))
    if not chunks:
        return "No text found."
    state["rag"] = RAGPipeline(chunks, embed=embed, generator=generator, reranker=reranker)
    return f"Indexed {len(chunks)} chunks from {len(files)} file(s)."


def ask(question):
    res = state["rag"].ask(question)
    src = "\n\n".join(f"[{i + 1}] {c.source} (chunk {c.chunk_id}): {c.text[:300]}..." for i, c in enumerate(res.sources))
    return res.answer, src


with gr.Blocks(title="Document QA") as demo:
    gr.Markdown("## Ask your documents (retrieval-augmented generation)")
    with gr.Row():
        up = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"], label="Upload documents (optional)")
        status = gr.Textbox(label="Index status", value=f"Indexed {len(state['rag'].chunks)} chunks from {folder}")
    up.upload(index_files, up, status)
    q = gr.Textbox(label="Question", value="Which project uses LoRA, and for what?")
    btn = gr.Button("Ask")
    ans, srcs = gr.Textbox(label="Answer"), gr.Textbox(label="Sources", lines=8)
    btn.click(ask, q, [ans, srcs])
demo.launch(share=a.share)
