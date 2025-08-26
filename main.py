from tracking.model import YOLOv8, DeepSORT
from tracking.utils import video_tracking, video_tracking_counting
from IPython.display import HTML
from base64 import b64encode
import os

def main():
    model_path = 'best.pt'  # Path to your YOLOv8 model
    video_path = 'istockphoto-1904315252-640_adpp_is.mp4'  # Path to your input video
    is_save_result = True  # Whether to save the output video
    fps = 30  # Frames per second for the output video

    # Initialize the detector and tracker
    detector = YOLOv8(model_path)
    tracker = DeepSORT()

    # Perform video tracking
    all_tracking_results = video_tracking_counting(video_path, detector, tracker, is_save_result)

    # Display the results in Jupyter Notebook
    output_video_path = 'tracking_results/output_video.avi'
    compressed_path = 'tracking_results/compressed_output.mp4'
    os.system(f'ffmpeg -i {output_video_path} -vcodec libx264 -crf 23 {compressed_path}')
    mp4 = open(compressed_path, 'rb').read()
    data_url = "data:video/mp4;base64," + b64encode(mp4).decode()
    return HTML(f'<video width="640" height="480" controls><source src="{data_url}" type="video/mp4"></video>')
        

if __name__ == "__main__":
    main()