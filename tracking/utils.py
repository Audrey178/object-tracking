import numpy as np 
import cv2
import os

def draw_detection(img, bboxes, scores, class_ids, ids, classes=['objects'], mask_alpha=0.3):
    height, width = img.shape[:2]
    np.random.seed(42)
    rng = np.random.default_rng(42)
    colors = rng.uniform(0,255, size = (len(classes), 3))
    
    mask_img = img.copy()
    det_img = img.copy()
    
    size = min([height, width]) * 0.0006
    text_thickness = int(min([height, width]) * 0.0015)
    
    # Draw bounding boxes and labels
    for bbox, score, class_id, id in zip(bboxes, scores, class_ids, ids):
        color = colors[class_id]
        
        x1, y1, x2, y2 = bbox.astype(int)
        
        cv2.rectangle(det_img, (x1, y1), (x2, y2), color, 2)
        
        cv2.rectangle(mask_img, (x1, y1), (x2, y2), color, -1)
        
        label = classes[class_id]
        caption = f"{label} {score:.2f} ID: {id}"
        (tw, th), _ = cv2.getTextSize(text=caption, fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=size, thickness=text_thickness)
        
        th = int(th * 1.2)
        cv2.rectangle(det_img, (x1, y1), (x1 + tw, y1 - th), color, -1)
        cv2.rectangle(mask_img, (x1, y1), (x1 + tw, y1 - th), color, -1)
        
        cv2.putText(det_img, caption, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), text_thickness, cv2.LINE_AA)
        cv2.putText(mask_img, caption, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), text_thickness, cv2.LINE_AA)
        
    return cv2.addWeighted(mask_img, mask_alpha, det_img, 1 - mask_alpha, 0)
        
def  video_tracking(video_path, detector, tracker, is_save_result=False, save_dir='tracking_results'):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    if is_save_result:
        os.makedirs(save_dir, exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        save_result_name = 'output_video.avi'
        save_result_path = os.path.join(save_dir, save_result_name)
        out = cv2.VideoWriter(save_result_path, fourcc, fps, (width, height))
        
    all_tracking_results = []
    tracked_ids = np.array([], dtype=int)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        bboxes, scores, class_ids = detector.detect(frame)
        
        tracker_pred = tracker.tracking(origin_frame=frame, 
                                         bboxes=bboxes, 
                                         scores=scores, 
                                         class_ids=class_ids)
        if tracker_pred.size > 0:
            bboxes = tracker_pred[:,:4]
            class_ids = tracker_pred[:,4].astype(int)
            tracking_conf_scores = tracker_pred[:,5]
            tracking_ids = tracker_pred[:,6].astype(int)
            
            # Get new tracking IDs
            new_ids = np.setdiff1d(tracking_ids, tracked_ids)
            
            # store new ids
            tracked_ids = np.concatenate((tracked_ids, new_ids))
            
            result_img = draw_detection(frame,bboxes, 
                                        tracking_conf_scores, 
                                        class_ids, 
                                        tracking_ids)
        else:
            result_img = frame
        
        all_tracking_results.append(result_img)
        
        if is_save_result:
            out.write(result_img)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
    # Release resources
    cap.release()
    if is_save_result:
        out.release()
    cv2.destroyAllWindows()
    return all_tracking_results
            
            
    
    