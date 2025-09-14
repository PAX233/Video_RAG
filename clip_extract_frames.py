import cv2
import numpy as np

def extract_keyframes(video_path, topK=5):
    cap = cv2.VideoCapture(video_path)
    keyframes = []
    flag, prev_frame = cap.read()
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    results = []

    while cap.isOpened():
        flag, frame = cap.read()
        if not flag:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        diff = cv2.absdiff(prev_gray, gray)
        diff_mean = np.mean(diff)
        results.append([frame,diff_mean])
        prev_gray = gray
    cap.release()
    results = sorted(results, key=lambda x:x[1], reverse=True)[0:topK]
    
    return [f[0] for f in results]

if __name__ == '__main__':
    video_path = './data/学历.mp4'
    res = extract_keyframes(video_path)

    for f in res:
        print(f)
        # cv2.imshow('frame', f)
        # cv2.waitKey(1000)
    # cv2.destroyAllWindows()
