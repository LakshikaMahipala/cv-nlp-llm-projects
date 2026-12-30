"""Classify an image file with a trained checkpoint.

python predict.py --model googlenet --ckpt results/googlenet/best.pt path/to/image.jpg
"""
import argparse

import torch
from PIL import Image
from torchvision import transforms

from cnnarch.data import CIFAR10_MEAN, CIFAR10_STD, CLASSES
from cnnarch.models import build_model

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--model", default="googlenet")
p.add_argument("--ckpt", required=True)
p.add_argument("--topk", type=int, default=3)
a = p.parse_args()

model = build_model(a.model)
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
model.eval()
tf = transforms.Compose([transforms.Resize(32), transforms.CenterCrop(32), transforms.ToTensor(),
                         transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
x = tf(Image.open(a.image).convert("RGB")).unsqueeze(0)
with torch.no_grad():
    prob = model(x).softmax(1)[0]
for p_, i in zip(*prob.topk(a.topk)):
    print(f"{CLASSES[i]:<12s} {p_.item():.3f}")
