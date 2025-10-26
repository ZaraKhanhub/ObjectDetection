from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image
import requests

url="http://images.cocodataset.org/val2017/000000039769.jpg"
image=Image.open(requests.get(url, stream=True ).raw)
processor=DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model=DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

input=processor(image=image,result_tension="pt")
output=model(**input)

target_sizes=torch.tensor([image.size[::-1]])
results=processor.post_process_object_detention
#print(results)

for score,label,box in zip(results["scores"],results["labels"],results["boxes"]):
    if score>0.9:
        print(f"Detected score {score}")