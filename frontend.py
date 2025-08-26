import streamlit as st 
from tracking.utils import video_tracking, video_tracking_counting
from tracking.model import YOLOv8, DeepSORT
import os

model_path = 'best.pt'   
is_save_result = True
compressed_path = 'tracking_results/output_video.mp4'


# Initialize the detector and tracker
detector = YOLOv8(model_path)
tracker = DeepSORT()

st.title("Person tracking in Mall")

option = st.selectbox('Choose a type of tracking!',
                       ("Counting all", "Counting for the region of interest"),
                       placeholder="Select type...")

st.header("Input video")
if option == "Counting all":
    uploaded_file = st.file_uploader("Choose a video file")
    if uploaded_file is not None:
        video_path = "temp_video.mp4"
        with open(video_path, "wb") as f:
            f.write(uploaded_file.read())
        st.video(uploaded_file)
    
        if st.button("Start Tracking"):
            with st.spinner("Processing video...", show_time=True):
                _, output_path = video_tracking(video_path, detector, tracker, is_save_result)
                os.system(f'ffmpeg -i {output_path} -vcodec libx264 -crf 23 {compressed_path}')
                st.success("Completed!")
                st.header("Output Video")
                st.video(compressed_path)
else:
    videov2_path = 'istockphoto-1904315252-640_adpp_is.mp4'
    video_reader = open(videov2_path, "rb")
    video_byte = video_reader.read()
    st.video(video_byte)
    
    if st.button("Demo"):
        with st.spinner("Processing video...", show_time=True):
            _, output_path = video_tracking_counting(videov2_path, detector, tracker, is_save_result)
            os.system(f'ffmpeg -i {output_path} -vcodec libx264 -crf 23 {compressed_path}')
            st.success("Completed!")
            st.header("Output Video")
            st.video(compressed_path)
                
                
        
        
    
    


    
        
