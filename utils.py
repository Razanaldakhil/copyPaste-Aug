from pathlib import Path



def LabelToPixelscordinate(labelf, image_w ,image_h):
    if not Path(labelf).exists():
            return []
    p=[]
            
           
    with open( labelf,"r", encoding="utf-8") as f:
       
        for line in f:
            parts=line.strip().split()
            if len(parts) != 5:  
                continue
            cnum =int(float(parts[0]))
            norm_x=float(parts[1])
            norm_y=float(parts[2])
            norm_w=float(parts[3])
            norm_h= float(parts[4])

            # norm to  pixel measurements
            box_pixel_width= image_w*norm_w
            box_pixel_height=norm_h*image_h
            center_pixel_x=norm_x*image_w
            center_pixel_y= norm_y*image_h

            #FININDG CORNER
            top_left_x= (center_pixel_x - (box_pixel_width / 2))
            top_left_y=(center_pixel_y-(box_pixel_height/2 ))
            bottom_right_x = (center_pixel_x + (box_pixel_width / 2))
            bottom_right_y = (center_pixel_y + (box_pixel_height / 2))
            p.append(
            (cnum, top_left_x, top_left_y, bottom_right_x, bottom_right_y)
        )
    return p

def iou(box1,box2):
    box1_x1 ,box1_y1,box1_x2,box1_y2= box1
    box2_x1 ,box2_y1,box2_x2,box2_y2=box2


    inter_x1 = max(box1_x1, box2_x1)
    inter_y1 = max(box1_y1, box2_y1)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a=(box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    area_b=(box2_x2 - box2_x1) * (box2_y2 - box2_y1)


    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


     








