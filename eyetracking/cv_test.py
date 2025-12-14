import cv2
import numpy as np

img = 255 * np.ones((400, 600, 3), dtype=np.uint8)
cv2.putText(img, "OpenCV Test Window", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
cv2.imshow("Test", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
