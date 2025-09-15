import faiss
import json
import os
import jieba
import numpy as np

import config
from clip_extract_frames import *
from clip_feature import *
from VL_text import extract_text_feature as extract_VL_text
from VL_text import extract_text_embeddings
from audio_text import extract_audio_text

from PIL import Image
from whoosh.index import create_in
from whoosh.fields import Schema, TEXT, ID
from whoosh.analysis import Tokenizer, Token
from tqdm import tqdm

class JiebaTokenizer(Tokenizer):
    def __call__(self, text, positions=True, **kwargs):
        tokens = jieba.cut(text)
        for token in tokens:
            t = Token()
            t.text = token
            if positions:
                t.pos = kwargs.get("pos", 0)
            yield t

def extract_clip_feature(path):
    type = 'video' if path.endswith('.mp4') else 'image'
    results = []

    if type == 'video':
        frames = extract_keyframes(path)
    else:
        frames = [Image.open(path)]
    
    for frame in frames:
        results.append(extract_vision_vector(frame))
    
    return results

if __name__ == "__main__":

    text_embeddings = []
    img_embeddings = []
    text_path_dict = {}
    img_path_dict = {}

    jieba_analyzer = JiebaTokenizer()

    schema = Schema(
        id = ID(stored = True, unique = True),
        content = TEXT(stored = True, analyzer = jieba_analyzer),
        audio_text = TEXT(stored = True, analyzer = jieba_analyzer)
    )

    if not os.path.exists('data/indexdir'):
        os.mkdir("indexdir")
    
    ix = create_in("./data/indexdir", schema)
    writer = ix.writer()
    path = './data/video'
    file_content = []

    for root, dirs, files in os.walk(path):
        for file in files:
            file_name = path + file

            # 1. clip img_feature
            img_vector_list = extract_clip_feature(file_name)
            for vector in img_vector_list:
                img_path_dict[len(img_path_dict)] = file_name
                img_embeddings.append(vector)

            # 2. VL text_feature
            text = extract_VL_text(file_name)

            text_vector = extract_text_embeddings(text)
            text_path_dict[len(text_path_dict)] = file_name
            text_embeddings.append(text_vector)

            # 3. audio text
            if file_name.endswith('.mp4'):
                audio_text = extract_audio_text(file_name)
            else:
                audio_text = ""

            # 4. whoosh db VL_text + audio_text
            writer.add_document(id = file_name, content = text, audio_text = audio_text)

            file_content.append(file + '\t' + text + '\t' +audio_text)
    writer.commit()

    # 5. faiss index
    img_index = faiss.IndexFlatL2(768)
    img_index.add(np.array(img_embeddings))

    text_index = faiss.IndexFlatL2(1024)
    text_index.add(np.array(text_embeddings))

    faiss.write_index(img_index, "./data/img_index.faiss")
    faiss.write_index(text_index, "./data/text_index.faiss")

    with open("./data/file_content", "w" ,encoding = "utf-8") as f:
        f.write("\n".join(file_content))
    
    with open("./data/text_path_dict.json", "w", encoding = "utf-8") as f:
        json.dump(text_path_dict, f, ensure_ascii = False)
    
    with open("./data/img_path_dict.json", "w", encoding = "utf-8") as f:
        json.dump(img_path_dict, f, ensure_ascii = False)