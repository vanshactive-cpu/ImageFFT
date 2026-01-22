import cv2
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Load image in grayscale
img = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found!")
    exit()

# STEP 2: Show original image
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')
plt.show()

# STEP 3: Apply 2D FFT
fft = np.fft.fft2(img)
fft_shifted = np.fft.fftshift(fft)

# STEP 4: Show frequency spectrum
magnitude = np.log(np.abs(fft_shifted) + 1)
plt.imshow(magnitude, cmap='gray')
plt.title("Frequency Domain")
plt.axis('off')
plt.show()

# STEP 5: Create Low-Pass Filter Mask
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2

mask = np.zeros((rows, cols), np.uint8)
radius = 40   # CHANGE THIS VALUE
cv2.circle(mask, (ccol, crow), radius, 1, -1)

# STEP 6: Apply mask
filtered_fft = fft_shifted * mask

# STEP 7: Inverse FFT
ifft_shift = np.fft.ifftshift(filtered_fft)
img_back = np.fft.ifft2(ifft_shift)
img_back = np.abs(img_back)

# STEP 8: Show filtered image
plt.imshow(img_back, cmap='gray')
plt.title("Low-Pass Filtered Image")
plt.axis('off')
plt.show()
