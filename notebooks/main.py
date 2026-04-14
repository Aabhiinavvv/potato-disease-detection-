from fastapi import FastAPI, UploadFile, File
import uvicorn
import numpy as np
from PIL import Image
import tensorflow as tf
from io import BytesIO
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = FastAPI()

MODEL_PATH = r"C:\Users\aabhi\Desktop\potatodisease\saved_models\plant_disease\1"

print("MODEL PATH:", MODEL_PATH)
print("EXISTS:", os.path.exists(MODEL_PATH))
print("FILES:", os.listdir(MODEL_PATH))

MODEL = tf.keras.layers.TFSMLayer(
    MODEL_PATH,
    call_endpoint="serving_default"
)
print("✅ Model Loaded Successfully")

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]


@app.get("/ping")
async def ping():
    return {"message": "Hello I'm Alive 🚀"}


def read_file_as_image(data: bytes) -> np.ndarray:
    image = Image.open(BytesIO(data)).convert("RGB")
    image = image.resize((256, 256))
    return np.array(image) / 255.0


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = read_file_as_image(contents)
        img_batch = np.expand_dims(image, 0).astype(np.float32)  # ✅ ensure correct dtype

        prediction = MODEL(img_batch)
        prediction = list(prediction.values())[0].numpy()

        predicted_class = CLASS_NAMES[np.argmax(prediction[0])]
        confidence = round(float(np.max(prediction[0])), 4)

        return {
            "class": predicted_class,
            "confidence": confidence
        }

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)  