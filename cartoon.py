import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, img = cap.read()

    # Convert to grayscale and apply median blur
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)

    # Detect edges
    edges = cv2.adaptiveThreshold(gray, 255,
                    cv2.ADAPTIVE_THRESH_MEAN_C,
                    cv2.THRESH_BINARY, 9, 9)

    # Apply bilateral filter to smooth image
    color = cv2.bilateralFilter(img, 9, 300, 300)

    # Combine edges with color
    cartoon = cv2.bitwise_and(color, color, mask=edges)

    cv2.imshow("Cartoon", cartoon)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()