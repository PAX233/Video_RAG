import config
from modelscope import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from sentence_transformers import SentenceTransformer

device = config.DEVICE
model_name = config.VL_MODEL
processor = AutoProcessor.from_pretrained(model_name)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, torch_dtype='auto', device_map = 'auto')

def extract_text_feature(path,query=None):
    type = "video" if path.endswith("mp4") else "image"
    if query==None:
        describe = '请描述这个' + ('视频' if type=='video' else '图片')
    else:
        describe = query
    
    message = [
        {
            'role': 'user',
            'content': [
                {
                    "type": type,
                    type: path,
                    "max_pixels": 360 * 420,
                    'fps' : 1.0,
                },
                {
                    "type": "text",
                    "text": describe
                }
            ]
        }
    ]

    text = processor.apply_chat_template(
        message,
        tokenize = False,
        add_generation_prompt = True
    )

    image_inputs, video_inputs, video_kwargs = process_vision_info(
        message,
        return_video_kwargs = True
    )

    inputs = processor(
        text = [text],
        images = image_inputs,
        videos = video_inputs,
        padding = True,
        return_tensors = 'pt',
        **video_kwargs
    ).to(device)

    generated_ids = model.generate(**inputs, max_new_tokens = 2048)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens = True,
        clean_up_tokenization_spaces = False
    )

    return output_text[0]

def normal(vector):
    ss = float(sum(s**2 for s in vector))
    return [float(s/ss) for s in vector]

embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
def extract_text_embeddings(text):
    # 获取文字特征
    text_embeddings = embedding_model.encode([text], prompt_name = "query")[0]
    return normal(text_embeddings)

if __name__ == '__main__':
    path = 'data/学历.mp4'
    query = '这个视频是关于什么的'
    print(extract_text_feature(path,query))

    path = 'data/pokemon.jpeg'
    query = '这个图片是关于什么的'
    text = extract_text_feature(path,query)
    print(text)

    embeddings = extract_text_embeddings(text)
    print(embeddings)
