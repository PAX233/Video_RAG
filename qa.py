import os
import jieba
import faiss
import json
import numpy as np

import config
import eval_answer
from clip_feature import extract_text_vector
from VL_text import extract_text_embeddings, extract_text_feature

from whoosh.index import open_dir
from whoosh.qparser import QueryParser


ix = open_dir('./data/indexdir')
text_index = faiss.read_index("text_index.faiss")
img_index = faiss.read_index("img_index.faiss")
with open("./data/img_path_dict", "r", encoding = "utf-8") as f:
    img_path_dict = json.load(f)
with open("./data/text_path_dict", "r", encoding = "utf-8") as f:
    text_path_dict = json.load(f)

def tfidf_search(query):
    words = jieba.cut(query)
    parser = QueryParser("content", schema = ix.schema)
    query = parser.parse(text = " OR ".join(words))

    results = []

    with ix.searcher() as searcher:
        hits = searcher.search(query)
        for hit in hits:
            results.append([hit["id"],hit.score])
    max_score = max(results, key = lambda s:s[1])[1]
    results = [[id,score/max_score] for id,score in results]
    return results

def covert_d2cos(d):
    return 1-d**2/2

def clip_search(query):
    vector = extract_text_vector(query)
    distance, ids = img_index.search(np.array([vector]), 20)
    results = [[img_path_dict[str(s)], covert_d2cos(d)] for s, d in zip(ids[0], distance[0])]
    return results

def text_search(query):
    vector = extract_text_embeddings(query)
    distance, ids = text_index.search(np.array([vector]), 20)
    results = [[text_path_dict[str(s)], covert_d2cos(d)] for s,d in zip(ids[0], distance[0])]
    return results

def build_id_to_docnum_map(ix):
    id_map = {}
    with ix.reader() as reader:
        for docnum in range(reader.doc_count_all()):
            doc = reader.stored_fields(docnum)
            id_map[doc["id"]] = doc["audio_text"] 
    return id_map

id_document_map = build_id_to_docnum_map(ix)

def qa(query, topk = 3):

    item_list1 = tfidf_search(query)
    item_list2 = clip_search(query)
    item_list3 = text_search(query)

    item_score = {}
    for s,score in item_list1 + item_list2 + item_list3:
        item_score[s] = item_score.get(s,0) + score
    item_score = sorted(item_score.items(), key = lambda x:x[1], reverse = True)[0:topk]

    result_score = []
    for item,score in item_score:
        audio = id_document_map[item]
        prompt = f"背景信息{audio}\n问题{query}\n 如果和问题不相关，直接输出不相关，不要输出无关内容"

        result = extract_text_feature(item,prompt)
        score = eval_answer.reranker(query, result)
        result_score.append([result, item, score])
        if score > 0.9:
            break
    answer, item, score = sorted(result_score, key = lambda x:x[2], reverse = True)[0]
    # item = f"data/videos/{item.split()[-1]}"
    return f'{answer}:\n{item}'

if __name__ == "__main__":
    query = "视频中是一个人在播放音乐"
    print(qa(query))