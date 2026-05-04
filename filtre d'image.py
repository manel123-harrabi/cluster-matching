import cv2

# read image
img = cv2.imread(r"C:\Users\pc\Desktop\cluster matching\automatic gearbox warning.jpg")

# convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# create CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

# apply CLAHE
clahe_img = clahe.apply(gray)

# show results
cv2.imshow("Original", gray)
cv2.imshow("CLAHE", clahe_img)

cv2.waitKey(0)
cv2.destroyAllWindows()