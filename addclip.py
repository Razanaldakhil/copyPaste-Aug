from pathlib import Path

from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import cv2
import yaml 
import numpy  as np
import json 
from collections import Counter, defaultdict

def loadclip( device,cfg):
    model=CLIPModel.from_pretrained(cfg['clip_model'])
    processor = CLIPProcessor.from_pretrained(cfg['clip_model'])
    model.to(device).eval()
    return model,processor

def embedImages(model,processor,images,device):
    #BGR to RBG
    imgz=[cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in images]
    inputs = processor(images=imgz, return_tensors="pt" ).to(device)
    with torch.no_grad():
        vision_outputs=model.vision_model(inputs.pixel_values)
        image_features=model.visual_projection(vision_outputs.pooler_output)
        embeddings = image_features / image_features.norm(dim=-1, keepdim=True)

    return embeddings.cpu().numpy()

def embedText(model,processor,texts,device):
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        text_outputs=model.text_model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
        text_features=model.text_projection(text_outputs.pooler_output)
        embeddings = text_features / text_features.norm(dim=-1, keepdim=True)

    return embeddings.cpu().numpy()

def classifyView(imgembs,txtembds,labels):
    similarity=imgembs@txtembds.T
    labels=np.array(labels)
    unilabels=np.unique(labels)
    class_scores = []
    for lbl in unilabels:
        mask = (labels == lbl)
        mean_score = similarity[:, mask].mean(axis=1)
        class_scores.append(mean_score)
    class_scores = np.stack(class_scores, axis=1)
    best_indices = class_scores.argmax(axis=1)
    predicted_labels = unilabels[best_indices]

    return predicted_labels, class_scores

 
def main():
    cfg =yaml.safe_load(open('config.yaml'))
    imgsrc=cfg['images']
    
    m = Path(f"{cfg['bank']}/meta.json")
    if not m.exists():
        print("you need to run buildBank first")
        return

    meta = json.loads(m.read_text(encoding="utf-8"))
    metadict=defaultdict(list)
    for i,item in enumerate(meta):
        metadict[item['src']].append(i)

    viewprompts=cfg['view_prompts']
    label=[]
    texts=[]
    
    for view ,prompts in (viewprompts.items()):
        for p in prompts:
            texts.append(p)
            label.append(view)
 
    device=torch.device("cuda") if torch.cuda.is_available( ) else torch.device("cpu")

    model ,processor=loadclip(device,cfg)
    txtemb=embedText(model,processor,texts,device)
    embs=np.zeros((len(meta),model.config.projection_dim),dtype=np.float32)
    
    for key, values in metadict.items():
        img = cv2.imread(f"{imgsrc}/{key}")
        if img is None:
            continue

        imgemb = embedImages(model, processor, [img], device)
        plabel, cscore = classifyView(imgemb, txtemb, label)
        plabel = str(plabel[0])

        crops = []                                
        for v in values:
            tx1, ty1, tx2, ty2 = meta[v]['bbox']
            crops.append(img[ty1:ty2, tx1:tx2])
            meta[v]['img_view'] = plabel

        embs[values] = embedImages(model, processor, crops, device)

    np.save(f"{cfg['bank']}/embs.npy", embs)

    with open(m, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"crops embedded: {len(meta)}")
    print(Counter(item.get('img_view', 'missing') for item in meta))












if __name__ == "__main__":
    main()
 
 