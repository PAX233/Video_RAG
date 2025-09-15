from PIL import Image
import requests
import config
import torch
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

device = config.DEVICE
model = ChineseCLIPModel.from_pretrained("./model/clip").to(device)
processor = ChineseCLIPProcessor.from_pretrained("./model/clip")

# url = "https://clip-cn-beijing.oss-cn-beijing.aliyuncs.com/pokemon.jpeg"
# image = Image.open(requests.get(url, stream=True).raw)
image = Image.open('./data/pokemon.jpeg')
# Squirtle, Bulbasaur, Charmander, Pikachu in English
texts = ["皮卡丘"]

# compute image feature
inputs = processor(images=image, return_tensors="pt").to(device)
image_features = model.get_image_features(**inputs)
image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)  # normalize

# compute text features
inputs = processor(text=texts, padding=True, return_tensors="pt").to(device)
text_features = model.get_text_features(**inputs)
text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)  # normalize

# compute image-text similarity scores
inputs = processor(text=texts, images=image, return_tensors="pt", padding=True).to(device)
outputs = model(**inputs)
logits_per_image = outputs.logits_per_image  # this is the image-text similarity score
print(logits_per_image)
probs = logits_per_image.softmax(dim=1)  # probs: [[1.2686e-03, 5.4499e-02, 6.7968e-04, 9.4355e-01]]
print(probs)
print(texts[torch.argmax(probs[0]).item()])
