"""Generate the Kaggle notebook of every project from one template.

Run from the repository root:  python tools/make_notebooks.py
Each notebook: fresh clone -> install pinned requirements -> print the
environment -> run the experiments -> package results/ (without model
weights) as a zip to download from the Kaggle "Output" tab.
"""
import json
import os

REPO = "https://github.com/LakshikaMahipala/cv-nlp-llm-projects.git"
BRANCH = "main"

PROJECTS = {
    "01-cnn-architectures-cifar10": {
        "title": "AlexNet vs GoogLeNet on CIFAR-10",
        "needs": "GPU T4 x1, Internet ON. Runtime about 75 min.",
        "steps": [
            ("Train the four models (30 epochs each)",
             "!python train.py --models alexnet_lrn alexnet_bn googlenet googlenet_noaux --epochs 30"),
            ("Plots", "!python plot_results.py\n!cat results/comparison.csv"),
        ],
    },
    "02-vit-sports-image-classification": {
        "title": "ViT-B/16 vs ResNet-50 on 100 Sports",
        "needs": "GPU T4 x1, Internet ON. The dataset **gpiosenka/sports-classification** is used from Add Input "
                 "if attached, otherwise downloaded automatically with kagglehub. Runtime about 60 min.",
        "steps": [
            ("Locate the dataset (attached input, or download with kagglehub)",
             "def find_split_root(top):\n"
             "    for root, dirs, _ in os.walk(top, followlinks=True):\n"
             "        if {'train', 'valid', 'test'} <= set(dirs):\n"
             "            return root\n"
             "    return None\n\n"
             "DATA = find_split_root('/kaggle/input')\n"
             "if DATA is None:\n"
             "    print('dataset not found under /kaggle/input - downloading gpiosenka/sports-classification with kagglehub')\n"
             "    import kagglehub\n"
             "    DATA = find_split_root(kagglehub.dataset_download('gpiosenka/sports-classification'))\n"
             "assert DATA, 'could not find train/ valid/ test/ folders'\n"
             "print(DATA, {s: len(os.listdir(os.path.join(DATA, s))) for s in ('train', 'valid', 'test')})"),
            ("ViT-B/16 full fine-tune", "!python train.py --data {DATA} --model vit_b16 --epochs 6"),
            ("ViT-B/16 linear probe", "!python train.py --data {DATA} --model vit_b16_linear --epochs 6"),
            ("ResNet-50 full fine-tune", "!python train.py --data {DATA} --model resnet50 --epochs 6 --lr 1e-4"),
            ("Comparison", "!python compare.py"),
        ],
    },
    "03-masked-autoencoder-pretraining": {
        "title": "Masked Autoencoder pre-training on CIFAR-10 and MNIST",
        "needs": "GPU T4 x1, Internet ON. Runtime about 3 h (the mask-ratio sweep adds about 1 h).",
        "steps": [
            ("MAE pre-training on CIFAR-10 (no labels)", "!python pretrain.py --dataset cifar10 --epochs 200 --mask-ratio 0.75"),
            ("Linear probe: MAE encoder vs random encoder",
             "CK = 'results/pretrain/cifar10_p4_m75/mae.pt'\n"
             "!python finetune.py --dataset cifar10 --mode linear --ckpt {CK}\n"
             "!python finetune.py --dataset cifar10 --mode linear"),
            ("Fine-tune: MAE init vs from scratch (100% labels)",
             "!python finetune.py --dataset cifar10 --mode finetune --epochs 50 --ckpt {CK}\n"
             "!python finetune.py --dataset cifar10 --mode finetune --epochs 50"),
            ("Label efficiency: 10% labels",
             "!python finetune.py --dataset cifar10 --mode finetune --epochs 100 --label-fraction 0.1 --ckpt {CK}\n"
             "!python finetune.py --dataset cifar10 --mode finetune --epochs 100 --label-fraction 0.1"),
            ("Mask-ratio sweep (shorter pre-training, linear probe)",
             "for m in [0.5, 0.75, 0.9]:\n"
             "    !python pretrain.py --dataset cifar10 --epochs 50 --mask-ratio {m} --out results/sweep\n"
             "    !python finetune.py --dataset cifar10 --mode linear --ckpt results/sweep/cifar10_p4_m{int(m*100)}/mae.pt --out results/eval_sweep"),
            ("MNIST", "!python pretrain.py --dataset mnist --epochs 50 --mask-ratio 0.75\n"
                      "!python finetune.py --dataset mnist --mode linear --ckpt results/pretrain/mnist_p4_m75/mae.pt\n"
                      "!python finetune.py --dataset mnist --mode finetune --epochs 15 --ckpt results/pretrain/mnist_p4_m75/mae.pt"),
            ("Tables", "!python summarize.py\nfrom IPython.display import Image\nImage('results/pretrain/cifar10_p4_m75/reconstructions.png')"),
        ],
    },
    "04-english-sinhala-translation": {
        "title": "English <-> Sinhala translation: Transformer from scratch vs NLLB-200",
        "needs": "GPU T4 x1, Internet ON. Runtime about 6.5 h: use **Save Version -> Save & Run All (Commit)** so it "
                 "runs in the background. Optional: to also score on FLORES+, accept the dataset terms at "
                 "huggingface.co/datasets/openlanguagedata/flores_plus and add a Kaggle secret named HF_TOKEN.",
        "steps": [
            ("Optional Hugging Face token (FLORES+)",
             "try:\n    from kaggle_secrets import UserSecretsClient\n    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')\n"
             "    print('HF_TOKEN set')\nexcept Exception as e:\n    print('no HF_TOKEN secret - FLORES+ will be skipped')"),
            ("Transformer from scratch (bidirectional, 150 min budget)", "!python train_scratch.py --time-budget-min 150"),
            ("NLLB-200 600M + LoRA fine-tuning (120 min budget)", "!python finetune_nllb.py --time-budget-min 120"),
            ("Evaluate all systems, both directions", "!python evaluate.py --systems nllb nllb_lora scratch"),
        ],
    },
    "05-sentence-bert-semantic-similarity": {
        "title": "BERT from scratch and Sentence-BERT on NLI",
        "needs": "GPU T4 x1, Internet ON. Runtime about 3.5 h.",
        "steps": [
            ("Pre-train our BERT-mini with MLM on WikiText-103 (60 min)", "!python pretrain_bert.py --time-budget-min 60"),
            ("SBERT from bert-base-uncased", "!python train_sbert.py --init hf:bert-base-uncased --tag bert_base --time-budget-min 100"),
            ("SBERT from our BERT-mini", "!python train_sbert.py --init results/bert_mini/bert.pt --tag bert_mini_ours --time-budget-min 40"),
            ("SBERT from random weights (control)", "!python train_sbert.py --init random --tag random_init --time-budget-min 40"),
            ("Summary", "import json, glob\nfor f in sorted(glob.glob('results/*/summary.json')):\n    print(json.load(open(f)))"),
        ],
    },
    "06-toxic-comment-distillation-lora": {
        "title": "Toxic comments: BERT teacher, odd/even-layer distillation, LoRA",
        "needs": "GPU T4 x1, Internet ON. Runtime about 2.5 h.",
        "steps": [
            ("Teacher: bert-base-uncased", "!python train.py --method teacher"),
            ("Student from odd layers", "!python train.py --method distill_odd"),
            ("Student from even layers", "!python train.py --method distill_even"),
            ("LoRA on bert-base-uncased", "!python train.py --method lora"),
            ("Comparison", "!python compare.py"),
        ],
    },
    "07-llm-preference-alignment-dpo": {
        "title": "DPO alignment of Qwen2.5-0.5B-Instruct on HH-RLHF",
        "needs": "GPU T4 x1, Internet ON. Runtime about 1.5 h.",
        "steps": [
            ("DPO with LoRA", "!python train_dpo.py --train-limit 12000"),
            ("Base vs DPO, judged by an independent reward model", "!python evaluate_dpo.py --n 200"),
        ],
    },
    "08-rag-document-question-answering": {
        "title": "Retrieval-augmented QA: BM25 vs dense vs hybrid vs rerank",
        "needs": "GPU T4 x1, Internet ON. Runtime about 40 min.",
        "steps": [("Benchmark on rag-mini-wikipedia", "!python evaluate.py --n 300")],
    },
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def build(name, spec):
    cells = [
        md(f"# {spec['title']}\n\nProject `{name}` of "
           f"[cv-nlp-llm-projects]({REPO[:-4]}).\n\n**Kaggle settings:** {spec['needs']}\n\n"
           "Run all cells top to bottom. When it finishes, download "
           f"`{name}_results.zip` from the Output tab."),
        code(f"import os, subprocess\nREPO = '{REPO}'\nBRANCH = '{BRANCH}'\nWORK = '/kaggle/working/cv-nlp-llm-projects'\n"
             "%cd /kaggle/working\n!rm -rf {WORK}\n!git clone --depth 1 -b {BRANCH} {REPO} {WORK}\n"
             f"%cd {{WORK}}/{name}\n!git log --oneline -1"),
        code("# torch / torchvision are preinstalled with CUDA on Kaggle; keep them\n"
             "!grep -v -E '^(torch|torchvision)' requirements.txt > /tmp/req.txt\n"
             "!pip install -q -r /tmp/req.txt"),
        code("import torch, platform\nprint('python', platform.python_version(), '| torch', torch.__version__,\n"
             "      '| cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')\n"
             "!pip list 2>/dev/null | grep -i -E '^(transformers|trl|peft|datasets|sentence-transformers|sacrebleu|torchvision) '\n"
             "!mkdir -p results && (python -c \"import torch,sys;print(torch.__version__)\"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv) > results/environment.txt"),
        code("!python -m pytest -q tests"),
    ]
    for title, cmd in spec["steps"]:
        cells += [md(f"## {title}"), code(cmd)]
    cells += [md("## Package results (model weights excluded)"),
              code(f"!cd .. && zip -qr /kaggle/working/{name}_results.zip {name}/results -x '*.pt' '*.safetensors' '*.bin' "
                   f"'*/trainer/*'\n!ls -lh /kaggle/working/*.zip")]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"},
                                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, spec in PROJECTS.items():
        path = os.path.join(root, name, "notebooks", "run_on_kaggle.ipynb")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(build(name, spec), open(path, "w"), indent=1)
        print("wrote", path)
