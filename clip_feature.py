import config
from PIL import Image
import torch
from transformers import ChineseCLIPModel, ChineseCLIPProcessor


def normal(vector):
    res = float(sum(s**2 for s in vector))
    return [float(s/res) for s in vector]


model_name = config.CLIP_MODEL
device = config.DEVICE
model = ChineseCLIPModel.from_pretrained(model_name).to(device)
processor = ChineseCLIPProcessor.from_pretrained(model_name)

def extract_vision_vector(image):
    # 判断图像大小裁切或拓展到224x224
    # if image.size != (224, 224):
    #     image = image.resize((224, 224))

    vision_model = model.vision_model
    inputs = processor(images=image, return_tensors = 'pt', padding = True).to(device)
    # vision_vector = model.visual_projection(vision_model(**inputs).pooler_output[0])
    vision_vector = model.get_image_features(**inputs)[0]
    return vision_vector / vision_vector.norm(p=2, dim=-1, keepdim=True)

def extract_text_vector(text):
    text_model = model.text_model
    inputs = processor(text = [text], return_tensors = 'pt', padding = True).to(device)
    # text_vector = model.text_projection(text_model(**inputs).pooler_output[0])
    text_vector = model.get_text_features(**inputs)[0]
    return text_vector / text_vector.norm(p=2, dim=-1, keepdim=True)

if __name__ == '__main__':
    img_path = './data/pokemon.jpeg'
    # img_path = './data/狗头.png'
    img = Image.open(img_path)

    text = '皮卡丘'
    # text = '这是一张黄色的狗头'
    # text = '动漫风格的头像'

    print(model)

    img_vector = extract_vision_vector(img)
    text_vector = extract_text_vector(text)

    similarity = sum(s1*s2 for s1,s2 in zip(img_vector, text_vector))
    print(f'图文向量相似度：{similarity}')

    print('*'*100)

    texts = ['妙蛙种子','杰尼龟','小火龙','皮卡丘']
    img = './data/pokemon.jpeg'
    img = Image.open(img)
    inputs = processor(images=img, text=texts, return_tensors="pt", padding=True).to(device)

    outputs = model(**inputs).logits_per_image
    print(f'皮卡丘得分：',outputs[-1])

    probs = outputs.softmax(dim=-1)
    print(f'皮卡丘概率：',probs[-1])

    print(f'预测结果：',texts[torch.argmax(probs[0]).item()])
