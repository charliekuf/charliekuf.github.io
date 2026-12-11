import cv2 as cv
import sys
import os
import random

    # Makes a list of BA-05 photo's directory
photosPath = r"C:\Users\charl\Desktop\Research Work\BA-05" # Directory where images are
photosName = os.listdir(photosPath)
samplePaths = [os.path.join(photosPath, name) for name in os.listdir(photosPath)]
nullTrainPath = r"C:\Users\charl\Desktop\Research Work\Images\trainingData\Null"
nullTestPath = r"C:\Users\charl\Desktop\Research Work\Images\testingData\Null"

def main():
    random.seed(472) 
    try: # generating a certain amount of images
        n = int(sys.argv[1])
    except ValueError:
        print("Use an integer pls")
        sys.exit()
    for i in range(0, n):
        img = cv.imread(random.choice(samplePaths)) # Gets a random image within the photos directory 
         # Generation of the first set of vertices for boxes (x,y)
        PointGenX = random.sample(list(range(1,4084)),1)[0] # Shrink range by 140 so secondary vertices don't go outside frame
        PointGenY = random.sample(list(range(1,2236)),1)[0]
         # Generation of second set of verticies for boxes (x2, y2)
        VertexStandardError = random.sample(list(range(35,140)),1)[0]
        PointGenX2 = PointGenX + VertexStandardError
        PointGenY2 = PointGenY + VertexStandardError

        croppedimg = img[ 
            int(PointGenY):int(PointGenY2),
            int(PointGenX):int(PointGenX2)
        ]
        if int(sys.argv[2]) < 0.5: # Use 0 for trainDataSet and 1 for testDataSet
            nullPath = nullTrainPath
        else:
            nullPath = nullTestPath
        cv.imwrite(os.path.join(nullPath, f'NullValue_{PointGenX}_{PointGenY}.jpg'), croppedimg)
        cv.waitKey(0)

main() # generates about 10 .jpgs per second (500 in 53 secs) & Runs faster if img = cv... gets moved before for loop

"""
LIMITATIONS 
- Only works for my laptop
- Vertex Standard Error isn't concrete
- Only applicable for other CLJ-Cams
"""