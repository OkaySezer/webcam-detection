from ultralytics import YOLO #
import cv2 # görüntü işleme için OpenCV kütüphanesini kullanıyoruz

#yolov8 modelini kullanıyoruz
model = YOLO("yolov8m.pt")

def detect_objects(frame):
    """
    verilen frame üzerinde nesne tespiti yapar ve tespit edilen nesneleri liste halinde verir
    Args:
        frame (numpy.ndarray): tespit yapılacak frame
    Returns:
        list: tespit edilen nesnelerin listesi
    """
    #modeli çalıştır
    results = model(frame, verbose=False)

    detected = []
    for result in results:
        for box in result.boxes:
            label = model.names[int(box.cls)] # nesne adını alıyoruz
            confidence = box.conf.item() # güven skorunu alıyoruz

            if confidence > 0.5: # güven skoru %50 den az olanları atla
                detected.append(label)
    
    return detected, results


def draw_boxes(frame, results):
    """
    verilen frame üzerinde tespit edilen nesnelerin kutularını çizer
    Args:
        frame (numpy.ndarray): kutuların çizileceği frame
        result (list): tespit edilen nesnelerin listesi
    Returns:
        numpy.ndarray: kutuların çizildiği frame
    """
    for result in results:
        for box in result.boxes:
           confidence = float(box.conf)
           if confidence > 0.5:
                # kutu koordinatları
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[int(box.cls)]
                # kutu çizimi
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                #label yazısı
                text = f"{label} {confidence:.0%}"
                cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return frame

