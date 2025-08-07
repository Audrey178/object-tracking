from ultralytics import YOLO 
import os 
import cv2 
import numpy as np
from deep_sort.deep_sort import nn_matching
from deep_sort.deep_sort.detection import Detection
from deep_sort.deep_sort.tracker import Tracker
from deep_sort.tools import generate_detections as gdet

class YOLOv8:
    def __init__(self, model_path:str):
        self.model = YOLO(model_path)
        
    def detect(self, source_img):
        """
        Detect objects in the source image using the YOLOv8 model.
        
        Args:
            source_img (str): Path to the image file or a numpy array representing the image.
        
        Returns:
            list: List of detected objects with their bounding boxes and confidence scores.
        """
        results = self.model.predict(source_img, verbose=False)[0]
        bboxes = results.boxes.xywh.cpu().numpy()
        bboxes[:, :2] = bboxes[:, :2] - (bboxes[:, 2:] / 2)
        scores = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy()
        return bboxes, scores, class_ids
    
class DeepSORT:
    def __init__ (self, 
                  model_path = 'resources/networks/mars-small128.pb',
                  max_cosine_distance = 0.7,
                  nn_budget = None,
                  classes = ['objects']
                  ):
        self.encoder = gdet.create_box_encoder(model_path, batch_size=1)
        self.metrics = nn_matching.NearestNeighborDistanceMetric('cosine', max_cosine_distance, nn_budget)
        self.tracker = Tracker(self.metrics)

        # Mapping class -> id
        key_list = []
        val_list = []
        for ID, class_name in enumerate(classes):
            key_list.append(class_name)
            val_list.append(ID)
        self.key_list = key_list
        self.val_list = val_list
        
    def tracking(self, origin_frame, bboxes, scores, class_ids):
        features = self.encoder(origin_frame, bboxes)
        detections = [Detection(bbox, score, class_id, feature) for bbox, score, class_id, feature in zip(bboxes, scores, class_ids, features)]
        self.tracker.predict()
        self.tracker.update(detections)
        
        tracked_bboxes = []
        for track in self.tracker.tracks:
            if not track.is_confirmed() or track.time_since_update > 5:
                continue
            bbox = track.to_tlbr()  # Get the bounding box in (min x, min y, max x, max y) format
            class_id = track.get_class()
            conf_score = track.get_conf_score()
            tracking_id = track.track_id
            tracked_bboxes.append(bbox.tolist() + [class_id, conf_score, tracking_id])
        
        tracked_bboxes = np.array(tracked_bboxes)
        return tracked_bboxes