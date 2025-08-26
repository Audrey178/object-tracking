import numpy as np 
import cv2
import os

def draw_detection(img, bboxes, scores, class_ids, ids, classes=['objects'], mask_alpha=0.3, count=0):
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
        
    # Vẽ ô vuông hiển thị count ở góc trên trái
    count_text = f"Count: {count}"
    (tw_count, th_count), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, size*1.5, text_thickness+1)
    cv2.rectangle(det_img, (5, 5), (5 + tw_count + 10, 5 + th_count + 10), (0, 0, 0), -1)
    cv2.putText(det_img, count_text, (10, 5 + th_count + 5), cv2.FONT_HERSHEY_SIMPLEX, size*1.5, (255, 255, 255), text_thickness+1, cv2.LINE_AA)
    
    return cv2.addWeighted(mask_img, mask_alpha, det_img, 1 - mask_alpha, 0)
        
def video_tracking(video_path, detector, tracker, is_save_result=False, save_dir='tracking_results'):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    save_result_path = None
    
    if is_save_result:
        os.makedirs(save_dir, exist_ok=True)
        save_result_name = 'output_video.avi'
        save_result_path = os.path.join(save_dir, save_result_name)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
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
            count = len(tracking_ids)
            
            result_img = draw_detection(frame,bboxes, 
                                        tracking_conf_scores, 
                                        class_ids, 
                                        tracking_ids, count = count)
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
    return all_tracking_results, save_result_path



def draw_attention_areas(mask_frame, det_frame, area, fontsize, thickness, count= 0):
    cv2.fillPoly(mask_frame, [area], color=(0, 0,255))
    caption = f"Count: {count}"
    x1, y1 = area[0]
    cv2.putText(det_frame, caption, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, fontsize, (0, 0, 255), thickness + 2, cv2.LINE_AA)
    cv2.putText(det_frame, caption, (x1, y1),cv2.FONT_HERSHEY_SIMPLEX, fontsize, (255, 255, 255), thickness, cv2.LINE_AA)
        
    return mask_frame, det_frame
        

def draw_detection_counting(img, bboxes, scores, class_ids, ids, classes=['objects'], mask_alpha=0.3, counting_area = None):
    height, width = img.shape[:2]
    np.random.seed(42)
    rng = np.random.default_rng(42)
    colors = rng.uniform(0,255, size = (len(classes), 3))
    
    mask_img = img.copy()
    det_img = img.copy()
    
    size = min([height, width]) * 0.0006
    text_thickness = int(min([height, width]) * 0.0015)  
    
    count = 0
    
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
        
        x_med = int((x1 + x2) / 2)
        y_med = int((y1 + y2) / 2)
        is_inside = cv2.pointPolygonTest(counting_area, (x_med, y_med), False)
        if is_inside >=0:
            count+=1
        
    # Draw attention areas
    mask_img, det_img = draw_attention_areas(mask_img, det_img, counting_area, fontsize= size*1.5, thickness=text_thickness, count=count)
    return cv2.addWeighted(mask_img, mask_alpha, det_img, 1 - mask_alpha, 0)
        
def video_tracking_counting(video_path, detector, tracker, is_save_result=False, save_dir='tracking_results'):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    save_result_path = None
    
    if is_save_result:
        os.makedirs(save_dir, exist_ok=True)
        save_result_name = 'output_video.avi'
        save_result_path = os.path.join(save_dir, save_result_name)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_result_path, fourcc, fps, (width, height))
        
    all_tracking_results = []
    tracked_ids = np.array([], dtype=int)
    
    counting_area = np.array([
                         (102 , 420), (116 , 302), (151 , 221), (259 , 153), (399 , 136), (519 , 172), (613 , 227), (677 , 292), (732 , 362), (762 , 410), (761 , 204), 
                         (647 , 135), (529 , 93), (437 , 68), (350 , 70), (258 , 70), (160 , 96), (87 , 164), (39 , 231), (11 , 301)],np.int32)
    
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
            count = len(tracking_ids)
            
            result_img = draw_detection_counting(frame,bboxes, 
                                        tracking_conf_scores, 
                                        class_ids, 
                                        tracking_ids, counting_area=counting_area)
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
    return all_tracking_results, save_result_path
            
    