import cv2

def mouse_callback(event, x, y, flag, param): 
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"({x} , {y})", end=", ")
        

video_path = "../istockphoto-1904315252-640_adpp_is.mp4"
cap = cv2.VideoCapture(video_path)
cv2.namedWindow("Video")
cv2.setMouseCallback("Video", mouse_callback)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    cv2.imshow("Video", frame)
    key = cv2.waitKey(30) & 0xFF
    if key == 27: 
        break

# Mouse clicked at: (195 , 156)
# Mouse clicked at: (444 , 111)
# Mouse clicked at: (393 , 44)
# Mouse clicked at: (181 , 64)

# Mouse clicked at: (619 , 172)
# Mouse clicked at: (737 , 288)
# Mouse clicked at: (758 , 239)
# Mouse clicked at: (628 , 157)

# Mouse clicked at: (195 , 156)
# Mouse clicked at: (444 , 111)
# Mouse clicked at: (393 , 44)
# Mouse clicked at: (181 , 64)

# Mouse clicked at: (128 , 175)
# Mouse clicked at: (55 , 350)
# Mouse clicked at: (7 , 347)
# Mouse clicked at: (111 , 175)