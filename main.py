import cv2
from detector import detect_objects, draw_boxes

cap = cv2.VideoCapture(0)  # Kamerayı başlat

if not cap.isOpened():
    print("Kamera açılamadı.")
    exit()


print("Kamera açıldı. Çıkmak için 'q' tuşuna basın.")

while True:
    ret, frame = cap.read()  # Kameradan bir kare oku
    if not ret:
        print("Kare okunamadı.")
        break
   
    # YOLO ile nesneleri tespit et
    detected, results = detect_objects(frame)

    # tespit edilen kutuları frame üzerine çiz
    frame = draw_boxes(frame, results)

    # tespit edilen nesneleri konsola yazdır
    if detected:
        print(f"Tespit edilenler: {set(detected)}")

    # frame'i ekranda göster
    cv2.imshow("YOLO Object Detection", frame)

    # 'q' tuşuna basılırsa döngüden çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# kaynakları serbest bırak
cap.release()
cv2.destroyAllWindows()