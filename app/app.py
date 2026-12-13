import os, io, json
import torch
from flask import Flask, request, jsonify
from PIL import Image
from torchvision import models, transforms

BASE = os.path.dirname(os.path.abspath(__file__))

# Load the trained model (made by the Kaggle notebook)
ckpt = torch.load(os.path.join(BASE, "model.pt"), map_location="cpu")
classes = ckpt["classes"]
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(2048, len(classes))
model.load_state_dict(ckpt["state_dict"])
model.eval()

# Load the metrics (also made by the notebook)
with open(os.path.join(BASE, "metrics.json")) as f:
    metrics = json.load(f)

# Same image preparation as the test images in training
tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = Flask(__name__)

@app.get("/accuracy")
def accuracy():
    return jsonify(metrics)

@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "send an image in the 'image' field"}), 400
    img = Image.open(io.BytesIO(f.read())).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    return jsonify({"label": classes[idx.item()], "confidence": round(conf.item(), 4)})

@app.get("/")
def home():
    return jsonify({"status": "ok", "endpoints": ["/accuracy", "/predict"]})