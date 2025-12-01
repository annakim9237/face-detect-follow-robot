import cv2

# Try to open the default camera (index 0)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Could not open the camera.")
    exit()

while True:
    # Read a single frame from the camera
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame from the camera.")
        break

    # Display the frame in a window
    cv2.imshow("Camera Test", frame)

    # Press 'q' to quit the window
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close the window
cap.release()
cv2.destroyAllWindows()

