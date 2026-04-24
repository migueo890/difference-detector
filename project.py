import cv2
import numpy as np

# Load images
img1 = cv2.imread("frame1.jpg")
img2 = cv2.imread("frame2.jpg")

if img1 is None or img2 is None:
    print("Error: could not load one of the images.")
    exit()

# Ensure same size
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))


# Normalize brightness before comparing
def normalize_brightness(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


img1 = normalize_brightness(img1)
img2 = normalize_brightness(img2)

# Convert to grayscale
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# Align images (correct slight camera movement)
orb = cv2.ORB_create(500)
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

if des1 is not None and des2 is not None:
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    good_matches = matches[:50]

    if len(good_matches) >= 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if M is not None:
            h, w = gray1.shape
            img1 = cv2.warpPerspective(img1, M, (w, h))
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)


# Absolute difference
diff = cv2.absdiff(gray1, gray2)

# Threshold (binary mask)
_, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

# MASK
kernel = np.ones((7, 7), np.uint8)

thresh_clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
thresh_clean = cv2.morphologyEx(thresh_clean, cv2.MORPH_CLOSE, kernel)
thresh_clean = cv2.dilate(thresh_clean, kernel, iterations=1)

# Find changed regions
contours, _ = cv2.findContours(thresh_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
result = img2.copy()

for contour in contours:
    area = cv2.contourArea(contour)

    if area > 500:
        x, y, w, h = cv2.boundingRect(contour)
        rect_area = w * h

        if rect_area == 0:
            continue

        density = area / rect_area

        # Ignore very thin or scattered shapes
        if density < 0.25:
            continue

        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.int32(box)

        cv2.drawContours(result, [box], 0, (0, 0, 255), 2)

        text_y = max(y - 10, 20)
        cv2.putText(
            result,
            "Difference",
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

# Percentage of difference
difference_percentage = (np.sum(thresh_clean > 0) / thresh_clean.size) * 100
print(f"Detected difference: {difference_percentage:.2f}%")

# Show results
cv2.imshow("Image 1 (aligned)", img1)
cv2.imshow("Image 2", img2)
cv2.imshow("Mask", thresh_clean)
cv2.imshow("Detected Differences", result)

cv2.waitKey(0)
cv2.destroyAllWindows()