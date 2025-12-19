import cv2
import matplotlib.pyplot as plt

img = cv2.imread("assets/image.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 100, 200)

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.title("Original"); plt.imshow(img_rgb)
plt.subplot(1,3,2); plt.title("Grayscale"); plt.imshow(gray, cmap='gray')
plt.subplot(1,3,3); plt.title("Edges"); plt.imshow(edges, cmap='gray')
plt.show()

