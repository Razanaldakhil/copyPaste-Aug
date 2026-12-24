'''
ttsain image ---> {sam -->CLIP }==>bank

output:
bank/
    crops/img.png   sam mask
    meta.json       precrop meta + sie
    emb.npy         CLIP
'''
import argparse
import json
from pathlib import Path
import os
import cv2
 
from ultralytics import SAM
import numpy as np
import yaml
from utils import (iou,LabelToPixelscordinate)



def filterClean(boxes,img_w,img_h,cnums,min_size,border,max_iou):
    fboxes=[]
  
    for i,box in enumerate(boxes):
        c=int(box[0])
        x1,y1,x2,y2=box[1:]
        overlap=False
        if c not in cnums:
            continue
        w=x2-x1
        h=y2-y1
        if min_size>=w or min_size>= h:
            continue
        if (y1<border or x1 <border) or ( y2>img_h-border or x2>img_w-border):
            continue
        for j,b in enumerate(boxes):
            if i==j:
                continue
            if (iou(box[1:],b[1:])>max_iou):
                overlap=True
                break
        if  overlap: 
            continue
        fboxes.append(box)
    
        

    return fboxes
        
        
def getSamMask(sam,img,boxes,):
    cboxes=[]
    if  not boxes :
        return []
    for b in boxes:
        cboxes.append(b[1:])

    results = sam(img, bboxes=cboxes, verbose=False)
    if results[0].masks is None:
        return []
    r = results[0].masks.data  # Shape (N, H, W)
    bmasks = r.cpu().numpy() > 0.5
    return bmasks


def keepGoodMasks(boxes,masks,min_frac):
    gmask=[]
    for b ,m in zip(boxes,masks):
        x1, y1, x2, y2 = map(int, b[1:])
        mzero=np.zeros_like(m)
        mzero[y1:y2,x1:x2]=m[y1:y2,x1:x2]
        frac = mzero[y1:y2, x1:x2].mean()

        if frac >= min_frac:
             gmask.append((b, mzero))
    return gmask

def saveCrop(img,box,mask,cropID,outDir,src):
    h,w=img.shape[:2]
    ys,xs=np.nonzero(mask)
    tx1, tx2 = map(int, [xs.min(), xs.max() + 1])
    ty1, ty2 = map(int, [ys.min(), ys.max() + 1])
    crop = img[ty1:ty2, tx1:tx2].copy()
    cmask = mask[ty1:ty2, tx1:tx2]
    alpha=cmask.astype(np.uint8)* 255
    stack=np.dstack([crop,alpha])
    out_path = f"{outDir}/crops/{cropID}-{Path(src).stem}.png"
    cv2.imwrite(out_path, stack)
    cls_id, bx1, by1, bx2, by2 = box
    wrel = (bx2 - bx1) / w
    hrel = (by2 - by1) / h
    bottomReal=by2/h

    return {
        "cropID": cropID,
        "src": src,
        "cls": int(cls_id),
        "path": out_path,
        "bbox": [tx1, ty1, tx2, ty2],
        "wreal": wrel,
        "hreal": hrel,
        "bottomReal": bottomReal,
    }

def main():
    cfg =yaml.safe_load(open('config.yaml'))
    model = SAM(cfg['sam_weights'])           

    bank_dir = Path(cfg['bank'])
    (bank_dir / "crops").mkdir(parents=True, exist_ok=True)   

    imgspath = Path(cfg['images'])
    labelspath = Path(cfg['labels'])

    cropID = 0
    metas = []
    n_imgs = 0
    allclasses={cfg['classes'][key]['id'] for key in cfg['classes']}


    for label in sorted(labelspath.glob("*.txt")):
        img_file = next((imgspath / f"{label.stem}{ext}" for ext in (".jpg", ".png", ".jpeg")
                         if (imgspath / f"{label.stem}{ext}").exists()), None)
        if img_file is None:
            continue

        img = cv2.imread(str(img_file))
        if img is None:
            continue
        n_imgs += 1
        img_h, img_w = img.shape[:2]

        boxes = LabelToPixelscordinate(str(label), img_w, img_h)
        cleanboxes = filterClean(boxes, img_w, img_h, allclasses
                                , cfg['filter']['min_size'], cfg['filter']['border'], cfg['filter']['max_iou'])
        if not cleanboxes:
            continue

        masks = getSamMask(model, img, cleanboxes)
        pairs = keepGoodMasks(cleanboxes, masks, cfg['filter']['min_frac'])

        for box, m in pairs:
            meta = saveCrop(img, box, m, cropID, str(bank_dir), img_file.name)
            metas.append(meta)
            cropID += 1
    
    with open(cfg['bank'] + "/meta.json", "w") as f:
        json.dump(metas, f, indent=2)

    print(f"images: {n_imgs} | crops saved: {cropID}")


if __name__ == "__main__":
    main()
 