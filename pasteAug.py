
from pathlib import Path

from transformers import SegformerForSemanticSegmentation ,SegformerImageProcessor
import torch
import numpy as np
import cv2
import yaml
import json 
from collections import defaultdict
from addclip import  loadclip,embedImages,embedText,classifyView
from utils import (iou,LabelToPixelscordinate)

def loadSeg(cfg, device):
    seg_model = SegformerForSemanticSegmentation.from_pretrained(cfg['seg_model']).to(device)
    seg_processor = SegformerImageProcessor.from_pretrained(cfg['seg_model'])
    seg_model.eval() 
    return seg_model, seg_processor,seg_model.config.id2label


def  regionMask(model, processor, img, region_names, id2label, device):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs) 
    logits = outputs.logits
    upsampled_logits = torch.nn.functional.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
    predicted_class_indices = upsampled_logits.argmax(dim=1)[0].cpu().numpy()
    notfindable = []   
    valid_ids = []

    for region_name in region_names:
        ids = [k for k, v in id2label.items() if v.strip().lower() == region_name.strip().lower()]
        if not ids:
            notfindable.append(region_name)
            continue
        else:
            valid_ids.extend(ids)
    if notfindable:
        available = [v.strip() for v in id2label.values()]
        raise SystemExit(
            f'area not found in segmentation model classes: {notfindable}\n'
            f'available classes: {available}'
        )
    
    return np.isin(predicted_class_indices, valid_ids)

def pickCandidates(img,imgname,boxes,clsID,bank,clip,topk):
    allowed=(bank['cls']==clsID)&(bank['src']!=imgname)
    crops=[]
    h,w=img.shape[:2]
    for box in boxes:
        c,x1,y1,x2,y2=box

        x1=int(max(0,min(x1,w)))
        y1=int(max(0,min(y1,h)))
        x2=int(max(0,min(x2,w)))
        y2=int(max(0,min(y2,h)))

        if int(c) != clsID or (x2-x1)<8 or (y2-y1)<8:
            continue
        crop=img[y1:y2, x1:x2]
        crops.append(crop)
    imgemb=embedImages(clip['model'], clip['processor'], [  img], clip['device'])

    preds,score =classifyView(imgemb,clip['textemb'], clip['labels'])
    view=str(preds[0])
    if crops:
        embs=embedImages(clip['model'], clip['processor'], crops, clip['device'])

        q=embs.mean(axis=0)
        norm=np.linalg.norm(q)
        q=q/norm
        sims=bank['embs']@q
        sims[~allowed]=-np.inf
        cand=np.argsort(-sims)[:topk]
        cand=cand[~np.isinf(sims[cand])]
    else:
        cand=np.flatnonzero(allowed&(bank['imgView']==view))
    return cand ,view


def fitsize(bottoms, heights):
    if len(bottoms) == 0 or len(heights) == 0:
        return None,None
 
    if len(bottoms) >= 3 and len(heights) >= 3 and (max(bottoms) - min(bottoms) > 0.05):
        a , b =np.polyfit(bottoms, heights, 1)
        if a<0:
            a=0
            b=np.median(heights)
    else:
        a=0
        b=np.median(heights)
    return a,b

def transformCrop(rgba ,view ,allowFlip,rng):
    
    if allowFlip and rng.random() < 0.5:
        rgba = cv2.flip(rgba, 1)

    
    if view == 'top':
        angle = rng.uniform(0, 360)
    elif view == 'oblique':
        angle = rng.uniform(-5, 5)
    else:                       
        return rgba

     
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin + w * cos) + 1
    new_h = int(h * cos + w * sin) + 1
    M[0, 2] += new_w / 2 - w / 2        
    M[1, 2] += new_h / 2 - h / 2
    rgba = cv2.warpAffine(rgba, M, (new_w, new_h), borderValue=(0, 0, 0, 0))
 
    ys, xs = np.nonzero(rgba[:, :, 3] > 10)
    if len(ys) == 0:
        return None
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

def tryPlace(rgba,mask,pts,boxes,a,b,contact,view,cfg,rng):
    H,W=mask.shape[:2]
    if len(pts) == 0:
        return None
    
    for _ in range(cfg['max_attempts']):
        y,x=pts[rng.choice(len(pts))]
        h_realpx=(a*(y/H)+b)*H*rng.uniform(0.85, 1.15)#h real for the new plcae
        if h_realpx<12:
            continue
        scale=h_realpx/rgba.shape[0]
        ch=int(h_realpx)
        cw=int(rgba.shape[1]*scale)
        if cw<1:
            continue
        resized=cv2.resize(rgba,(cw,ch))

        if contact == "ground":
            x1,y1=x-cw//2,y-ch
        else:
            x1,y1=x-cw//2,y-ch//2
        x2,y2=x1+cw,y1+ch
        if x1<0 or y1 <0 or x2>W or y2>H:#inside the img
            continue

        alpha=resized[:, :, 3]>127
        under=mask[y1:y2, x1:x2]
        if contact=='ground':
            strip=max(1,int(ch*0.15))
            part=alpha[-strip:]
            region=under[-strip:]
        elif contact=='air':
            part,region=alpha,under
        else:
            part=None

        if part is not None:
            if part.sum()==0 or region[part].mean()<cfg['min_coverage']:
                continue

        newbox=(x1,y1,x2,y2)
        bad=False
        for box in boxes:
            old=box[1:]

            inter_x1 = max(newbox[0], old[0])
            inter_y1 = max(newbox[1], old[1])
            inter_x2 = min(newbox[2], old[2])
            inter_y2 = min(newbox[3], old[3])
            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter = inter_w * inter_h
            if inter==0:
                continue
            area_new=(newbox[2] - newbox[0]) * (newbox[3] - newbox[1])
            area_old=(old[2] - old[0]) * (old[3] - old[1])
        
            if inter/area_old > cfg['max_overlap'] or inter/area_new > cfg['max_overlap']:
                bad=True
                break
            if view !='top'and y2<old[3]:
                bad=True
                break
        if bad :
            continue
        return x1,y1,resized
    return None



def blend(img, resized, x1, y1, useShadow ,view):
    ch ,cw = resized.shape[:2]
    a= resized[:,:,3].astype(np.float32) / 255
    k=3 if min (ch,cw) < 40 else 5
    a= cv2.GaussianBlur(a, (k, k),0)
    if useShadow and view != 'top':
        sh=np.zeros((ch, cw), dtype=np.float32)
        center= (cw // 2, int(ch  *0.95))
        axes=(max(1, int(cw * 0.45)), max(1, int(ch * 0.08)))
        cv2.ellipse(sh, center, axes, 0, 0, 360, 1.0, -1)
        sh=cv2.GaussianBlur(sh, (0,0),max(1,cw*0.05))
        bg=img[y1:y1+ch, x1:x1+cw].astype(np.float32)
        bg*=(1-0.5*sh[..., None])
        img[y1:y1+ch, x1:x1+cw] = bg.astype(np.uint8)
    bg=img[y1:y1+ch, x1:x1+cw].astype(np.float32)
    fg=resized[:,:,:3].astype(np.float32)
    a3=a[..., None]
    img[y1:y1+ch, x1:x1+cw] = (a3 * fg + (1 - a3) * bg).astype(np.uint8)
    return img

def updateLabel(boxes,x1,y1,resized,clsID,cfg):
    alpha=resized[:,:,3]>127
    ys,xs=np.nonzero(alpha)
    new=(clsID,x1+xs.min(),y1+ys.min(),x1+xs.max()+1,y1+ys.max()+1)

    ch,cw=resized.shape[:2]
    x2,y2=x1+cw,y1+ch
    kept=[]
    for box in boxes:
        c,bx1,by1,bx2,by2=box
        ix1,iy1=int(max(bx1, x1)),int(max(by1, y1))
        ix2,iy2=int(min(bx2, x2)),int(min(by2, y2))

        if ix2 <= ix1 or iy2 <= iy1:
            kept.append(box)
            continue
        coverd =alpha[iy1-y1:iy2-y1, ix1-x1:ix2-x1].sum()
        areaold=(bx2-bx1)*(by2-by1)
        if coverd/areaold <= cfg['drop_threshold']:
        
            kept.append(box)
    kept.append(new)
    return kept

def writeYolo(path, boxes, W, H):
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, min(x1, W)), max(0, min(x2, W))      # keep inside the image
        y1, y2 = max(0, min(y1, H)), max(0, min(y2, H))
        if x2 - x1 < 2 or y2 - y1 < 2:                       # too small after clipping
            continue
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        w, h = (x2 - x1) / W, (y2 - y1) / H
        lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else "")) 

def main():
    cfg =yaml.safe_load(open('config.yaml'))
    allowFlip=cfg.get('flip', False)
    rng = np.random.default_rng(42)

    
    
    m = Path(f"{cfg['bank']}/meta.json")
    if not m.exists():
        print("you need to run buildBank first")
        return

    meta = json.loads(m.read_text(encoding="utf-8"))
    embs = np.load(f"{cfg['bank']}/embs.npy")
    cls=np.array([item['cls'] for item in meta])
    imgView=np.array([item['img_view'] for item in meta])
    src=np.array([item['src'] for item in meta])
    breal=np.array([item['bottomReal'] for item in meta])
    hreal=np.array([item['hreal'] for item in meta])

    
    bank={
        'embs': embs,
        'cls': cls,
        'imgView': imgView,
        'src': src,
        'bottomReal': breal,
        'hreal': hreal
    }
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    modelseg ,processorseg,id2label = loadSeg(cfg, device)
    seg={
                "model" : modelseg,
                "processor": processorseg,
                "device" : device,
                "id2label": id2label    
                          }
    viewprompts=cfg['view_prompts']
    label=[]
    texts=[]
    
    for view ,prompts in (viewprompts.items()):
        for p in prompts:
            texts.append(p)
            label.append(view)
    modelclip ,processorclip=loadclip(device,cfg)
    txtemb=embedText(modelclip,processorclip,texts,device)


    clip={
        "model" : modelclip,
        "processor": processorclip,
        "device" : device,
        "textemb": txtemb ,
        "labels" : label
    }
    Size={}
    unic =  np.unique(bank['cls']) 
    univ= np.unique(bank['imgView']) 
    for c in  unic:
        for v in univ:
            sel=(bank['cls']==c)&(bank['imgView']==v)
            if np.any(sel):
                bottoms=bank['bottomReal'][sel]
                heights=bank['hreal'][sel]
                a, b = fitsize(bottoms, heights)
                Size[(int(c), str(v))] = (a, b)
    for c in unic:
        sel = bank['cls'] == c
        Size[(int(c), 'all')] = fitsize(bank['bottomReal'][sel], bank['hreal'][sel])

    # ---- where the backgrounds come from ----
    if cfg.get('bg_images'):                          # external backgrounds
        imgspath   = Path(cfg['bg_images'])
        labelspath = Path(cfg['bg_labels']) if cfg.get('bg_labels') else None
    else:                                             # default: the train set itself
        imgspath   = Path(cfg['images'])
        labelspath = Path(cfg['labels'])
    prefix = cfg.get('out_prefix', '')

    outImgs  = Path(cfg['out_images'])
    outLbls  = Path(cfg['out_labels'])
    debugDir = Path(cfg['debug_dir']) if cfg.get('debug_dir') else None
    outImgs.mkdir(parents=True, exist_ok=True)
    if debugDir:
        debugDir.mkdir(parents=True, exist_ok=True)

    stats = {'images': 0, 'augmented': 0, 'pasted': 0,
             'no_region': 0, 'no_candidates': 0, 'no_size': 0}

    imgFiles = sorted(p for p in imgspath.iterdir()
                      if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})

    for img_file in imgFiles:
        if rng.random() > cfg['prob']:
            continue
        img0 = cv2.imread(str(img_file))
        if img0 is None:
            continue
        stats['images'] += 1
        H, W = img0.shape[:2]

        # labels: empty list if there is no labels folder or no file for this image
        if labelspath is None:
            boxes0 = []
        else:
            boxes0 = LabelToPixelscordinate(str(labelspath / f"{img_file.stem}.txt"), W, H)
 

        # ---- per class: things that stay the same for every copy ----
        plans = []
        for name, ccfg in cfg['classes'].items():
            clsID = ccfg['id']

            mask = regionMask(seg['model'], seg['processor'], img0, ccfg['regions'],
                              seg['id2label'], seg['device'])
            if not mask.any():
                stats['no_region'] += 1
                continue

            cand, view = pickCandidates(img0, img_file.name, boxes0, clsID, bank, clip, cfg['topk'])
            if len(cand) == 0:
                stats['no_candidates'] += 1
                continue

            own = [bx for bx in boxes0 if int(bx[0]) == clsID]
            if own:    # size from the objects already in this image
                a, b = fitsize([bx[4] / H for bx in own], [(bx[4] - bx[2]) / H for bx in own])
            else:      # size from the bank: this view, otherwise all views of the class
                a, b = Size.get((clsID, view), (None, None))
                if a is None:
                    a, b = Size.get((clsID, 'all'), (None, None))
            if a is None:
                stats['no_size'] += 1
                continue

            plans.append((clsID, ccfg, mask, cand, view, a, b))

        if not plans:
            continue

        # ---- make the augmented copies ----
        for k in range(cfg.get('copies', 1)):
            img = img0.copy()               # never touch the original
            boxes = list(boxes0)
            newBoxes = []

            for clsID, ccfg, mask0, cand, view, a, b in plans:
                mask = mask0.copy()         # each copy starts from the clean mask
                pts = np.argwhere(mask)
                n = int(rng.integers(cfg['min_paste'], cfg['max_paste'] + 1))

                for _ in range(n):
                    i = int(cand[rng.integers(len(cand))])
                    rgba = cv2.imread(meta[i]['path'], cv2.IMREAD_UNCHANGED)
                    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
                        continue
                    rgba = transformCrop(rgba, view, ccfg.get('flip', False), rng)
                    if rgba is None:
                        continue

                    spot = tryPlace(rgba, mask, pts, boxes, a, b, ccfg['contact'], view, cfg, rng)
                    if spot is None:
                        continue
                    x1, y1, resized = spot

                    img = blend(img, resized, x1, y1, ccfg.get('shadow', False), view)
                    boxes = updateLabel(boxes, x1, y1, resized, clsID, cfg)
                    newBoxes.append(boxes[-1])

                    # block this area so the next paste can't land on top of it
                    ch, cw = resized.shape[:2]
                    mask[y1:y1 + ch, x1:x1 + cw][resized[:, :, 3] > 127] = False

            if not newBoxes:
                continue

            outName = f"{prefix}{img_file.stem}_cp{k}"
            cv2.imwrite(str(outImgs / f"{outName}{img_file.suffix}"), img)
            writeYolo(outLbls / f"{outName}.txt", boxes, W, H)
            stats['augmented'] += 1
            stats['pasted'] += len(newBoxes)

            if debugDir:                    # green = original labels, red = pasted
                dbg = img.copy()
                for bx in boxes:
                    color = (0, 0, 255) if bx in newBoxes else (0, 200, 0)
                    cv2.rectangle(dbg, (int(bx[1]), int(bx[2])), (int(bx[3]), int(bx[4])), color, 2)
                cv2.imwrite(str(debugDir / f"{outName}.jpg"), dbg)
    print(stats)    
 

if __name__ == "__main__":
    main()
 
 
