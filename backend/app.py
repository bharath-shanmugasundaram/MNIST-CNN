from flask import Flask, request, jsonify, send_from_directory
import torch as t
import torch.nn as nn
import numpy as np
from flask_cors import CORS
import torchvision.transforms as transforms

app = Flask(__name__, static_folder="../Frontend/dist", static_url_path="")

CORS(app, resources={r"/predict": {"origins": "http://localhost:3000"}})


import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()

        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)

        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)

        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(16, 120, kernel_size=4)
        
        self.fc1 = nn.Linear(120, 84)
        
        self.fc2 = nn.Linear(84, 10)

    def forward(self, x):
        x = t.tanh(self.conv1(x))
        x = self.pool1(x)

        x = t.tanh(self.conv2(x))
        x = self.pool2(x)

        x = t.tanh(self.conv3(x))

        x = x.view(x.size(0), -1)

        x = t.tanh(self.fc1(x))
        
        x = self.fc2(x)
        
        return x




model = LeNet()  
model.load_state_dict(t.load("model.pth"))
model.eval()  


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

@app.errorhandler(404)
def not_found(e):
    return send_from_directory(app.static_folder, "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = data.get("features", None)
    if features is None or len(features) != 784:
        return jsonify({"error": f"Expected {784} features, got {len(features) if features else 0}"}), 400
    
    x = np.array(features, dtype=np.float32)  
    x = x.reshape(1, 28, 28)                  
    
    x = t.tensor(x, dtype=t.float32).unsqueeze(0)  


    with t.no_grad():
        logits = model(x)  
        probs = nn.Softmax(dim=1)(logits) 
        pred_class = t.argmax(probs, dim=1).item()  
        pred_prob = probs[0, pred_class].item()   

    return jsonify({
        "probability": pred_prob,
        "prediction": pred_class,
    })


if __name__ == "__main__":
    app.run(debug=True)
