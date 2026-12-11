import tensorflow as tf

trainingPath = r"C:\Users\charl\Desktop\Research Work\Images\trainingData" # dir for training values
testingPath =r"C:\Users\charl\Desktop\Research Work\Images\testingData" # dir for testing vlaues
train_dataset = tf.keras.utils.image_dataset_from_directory( # Fetching data from folder; Resizing and assigning labels to said data
    trainingPath,
    image_size = (224, 224), # MobileNetV2 takes specific parameters for shape
    batch_size = 16,
    label_mode = "binary",  # Labels each image with either a 0 (Bud) or 1 (Null)
    class_names = ["Buds", "Null"],
    shuffle = True,
    seed = 472,
)

test_dataset = tf.keras.utils.image_dataset_from_directory( # Same stuff for train_dataset; Except shuffle
    testingPath,
    image_size = (224, 224), 
    batch_size = 16,
    label_mode = "binary",  
    class_names = ["Buds", "Null"],
    shuffle = False, # Redundant to shuffle for testing
)
    # Establish the first layers of the neural network w/ MobileNet
modelBase = tf.keras.applications.MobileNetV2( # A pretrained model for first layers 
    input_shape = (224, 224, 3), # 224x224 is the size, 3 is how many colors (RGB)
    include_top = False, # Needed so that I can add my own pooling & output layer
    weights = "imagenet", 
)

modelBase.trainable = False # Makes it so the pretrained model's weights don't change during first training run

    # Connecting layers to the classifier 
inputs = tf.keras.Input(shape =(224, 224, 3)) # Defines input imgs as the same dimensions as input_shape
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs) # Scaling the input into dimensions that MobileNetV2 wants
x = modelBase(x, training=False) # Gets feature maps from inputs
x = tf.keras.layers.GlobalMaxPooling2D()(x) # Function for "pooling" feature maps to recognise patterns
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x) # Makes the output a nubmer 0-1; 0 = Bud and 1 = Binary

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer="adam", # adjusts training weights
    loss="binary_crossentropy", # measures how far labelling was from training data
    metrics=["accuracy"], # gives the ratio of correct predictions
)

history = model.fit(
    train_dataset,
    epochs=10,
)

model.save("bud_classifier.keras")

test_loss, test_accuracy = model.evaluate(test_dataset)
print("Test accuracy:", test_accuracy)