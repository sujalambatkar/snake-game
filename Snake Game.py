# 1. Load Snake game tools
import cv2
import imutils
import numpy as np

# Constants
MAX_SCORE = 5
MAX_LENGTH_CAPACITY = 20
APPLE_RADIUS = 3
SNAKE_RADIUS_THRESHOLD = 10
DISTANCE_THRESHOLD = 3.5

# Game state variables
score = 0
length_capacity = 0
snake_body = []
is_winner = False
apple_position = None
center = None

# Distance calculation function
def calculate_distance(point1, point2):
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

def generate_random_apple_position(frame_shape):
    x = np.random.randint(30, frame_shape[1] - 30)
    y = np.random.randint(100, 350)
    return (x, y)


cap = cv2.VideoCapture(0)
while True:
  # 2. Capture and process image to Snake Game frame
  ret, frame = cap.read()
  img = imutils.resize(frame.copy(), width=600)
  img = cv2.GaussianBlur(img, (11, 11), 0)
  img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


  # 3. Draw an apple if not present
  if apple_position is None:
      apple_position = generate_random_apple_position(frame.shape)

  cv2.circle(frame, apple_position, APPLE_RADIUS, (0, 0, 255), -1)


  # 4. Move the snake with an object of color
  # Create mask for color below (snake controller)
  color_lower_bound = (29, 86, 18)
  color_upper_bound = (93, 255, 255)
  mask = cv2.inRange(img_hsv, color_lower_bound, color_upper_bound)
  mask = cv2.erode(mask, None, iterations=2)
  mask = cv2.dilate(mask, None, iterations=2)

  # Find contours of the masked image
  contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  contours = imutils.grab_contours(contours)# 5. Check if snake ate the apple
  if contours:
      largest_contour = max(contours, key=cv2.contourArea)
      (x, y), radius = cv2.minEnclosingCircle(largest_contour)

      moments = cv2.moments(largest_contour)
      if moments['m00'] != 0:
          center = (int(moments['m10'] / moments['m00']), int(moments['m01'] / moments['m00']))

          if radius > SNAKE_RADIUS_THRESHOLD:
              cv2.circle(frame, center, 2, (0, 0, 255), 3)

              if len(snake_body) > length_capacity:
                  snake_body = snake_body[1:]

              if 'prev_center' in locals() and calculate_distance(prev_center, center) > DISTANCE_THRESHOLD:
                  snake_body.append(center)

              # Check if the snake has eaten the apple
              if calculate_distance(apple_position, center) < APPLE_RADIUS:
                  score += 1
                  if score == MAX_SCORE:
                      is_winner = True
                  length_capacity += 1
                  apple_position = None


  # 6. Update the snake on game frame
  for i in range(1, len(snake_body)):
      if snake_body[i - 1] is None or snake_body[i] is None:
          continue
      r, g, b = np.random.randint(0, 255, 3)
      thickness = int(len(snake_body) / MAX_LENGTH_CAPACITY + 2) + 2
      cv2.line(frame, snake_body[i], snake_body[i - 1], (int(r), int(g), int(b)), thickness)


  # 7. Update the score on game frame
  cv2.putText(frame,'Score :'+str(score),(450,100),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,203),2)
  # Show winning message if applicable
  if is_winner:
      cv2.putText(frame, 'YOU WIN !!', (100, 250), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 0), 3)

  # Show the updated game frame
  cv2.imshow('Live Feed', frame)
  prev_center = center

  # Exit on 'q' key press
  if cv2.waitKey(10) == ord('q'):
      break


cap.release()
cv2.destroyAllWindows()
exit()
