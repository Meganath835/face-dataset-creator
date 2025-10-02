import cv2
import os

# Define paths and filenames
haar_file = 'haarcascade_frontalface_default.xml'
datasets = 'datasets'
sub_data = 'Meganath'  

# Create the full path for the person's dataset
path = os.path.join(datasets, sub_data)

# Create the directory if it doesn't exist
if not os.path.isdir(path):
    os.makedirs(path) # Use makedirs to create parent directories if needed
    print(f"Directory '{path}' created.")

# Define the standard size for the face images
(width, height) = (130, 100) # Changed height for a more standard aspect ratio

# Load the Haar Cascade classifier for face detection
face_cascade = cv2.CascadeClassifier(haar_file)

# Start the webcam (use 0 for default, 1 for secondary)
webcam = cv2.VideoCapture(0) 

# Initialize image count
count = 1
print("Starting dataset creation. Position your face in the frame. Capturing 30 images.")

# Loop to capture 30 images
while count < 31:
    # Read a frame from the webcam
    (_, im) = webcam.read()
    
    # Convert the frame to grayscale
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the grayscale image
    faces = face_cascade.detectMultiScale(gray, 1.3, 4)
    
    # Loop through all detected faces
    for (x, y, w, h) in faces:
        # Draw a rectangle around the detected face on the original color image
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 2)
        
        # Crop the face region from the grayscale image
        face = gray[y:y + h, x:x + w]
        
        # Resize the cropped face to the standard size
        face_resize = cv2.resize(face, (width, height))
        
        # Define the full path for the image to be saved
        image_path = os.path.join(path, f'{count}.png')
        
        # Save the resized face image
        cv2.imwrite(image_path, face_resize)
        
        print(f"Image {count} captured and saved to {image_path}")
        
        # Increment the counter
        count += 1
    
    # Display the live video feed with the rectangle
    cv2.imshow('Creating Dataset', im)
    
    # Wait for 10 milliseconds before capturing the next frame
    key = cv2.waitKey(10)
    # Allow breaking the loop early by pressing 'q'
    if key == ord('q'):
        break

# Release the webcam and close all windows
webcam.release()
cv2.destroyAllWindows()
print("Dataset creation complete.")