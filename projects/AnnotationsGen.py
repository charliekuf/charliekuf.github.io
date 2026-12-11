import json
import os
import cv2 as cv

# Directory paths for everything
photosPath = r"C:\Users\charl\Desktop\Research Work\BA-05"
annPath = r"C:\Users\charl\Desktop\Research Work\ForAnnotationGen.json" # Seperate from my CWK Annotations
trainBudPath = r"C:\Users\charl\Desktop\Research Work\Images\trainingData\Buds"
trainBloomPath = r"C:\Users\charl\Desktop\Research Work\Images\trainingData\Blooms"
trainSenescentPath = r"C:\Users\charl\Desktop\Research Work\Images\trainingData\Senescents"
testBudPath = r"C:\Users\charl\Desktop\Research Work\Images\testingData\Buds"
testBloomPath = r"C:\Users\charl\Desktop\Research Work\Images\testingData\Blooms"
testSenescentPath =r"C:\Users\charl\Desktop\Research Work\Images\testingData\Senescents"


f = open(annPath,)
data = json.load(f) # Loads json file as dictionary
    
for info in data.values():
    fullImg = os.path.join(photosPath, info["filename"]) # Upload full imgs first
    img = cv.imread(fullImg)
    for region in info["regions"]:
        shapeAtt = region["shape_attributes"]
        dim = [shapeAtt["x"], shapeAtt["y"], shapeAtt["width"], shapeAtt["height"]] #dim = dimensions; taking meta data for cropping
        croppedimg = img[
            int(dim[1]):int(dim[1] + dim[3]), # 0=x; 1=y; 2=width; 3=height 
            int(dim[0]):int(dim[0] + dim[2])
        ]

        imgNumb = int(info["filename"].removeprefix("WSCT").removesuffix(".JPG")) # Portioning images to training & testing data
        if imgNumb < 2000:
            budPath = trainBudPath
            bloomPath = trainBloomPath
            senePath = trainSenescentPath
        else:
            budPath = testBudPath
            bloomPath = testBloomPath
            senePath = testSenescentPath
        try: # In case I annotate something without labeling it
            flowerStage = list(region["region_attributes"].values())[0]
        except IndexError: 
             print (f"{info["filename"]}_{dim[0]}", "region_att dictionary is weird")
        if flowerStage == "Bud":
            cv.imwrite(os.path.join(budPath,f"{dim[0]}_{info["filename"]}"), croppedimg) # Make directory for each stage
        elif flowerStage == "Bloom":
            cv.imwrite(os.path.join(bloomPath,f"{dim[0]}_{info["filename"]}"), croppedimg)
        elif flowerStage == "Senescent":
            cv.imwrite(os.path.join(senePath,f"{dim[0]}_{info["filename"]}"), croppedimg)
        else:
            print(info["filename"], "isn't labelled correctly") # Happens if I label w/ Eriogonum but not the floriation stage
            
f.close()

