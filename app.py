from flask import Flask, render_template, request
from PIL import Image
import torch
from torchvision import transforms, models
import os

# ========================
# Flask App Setup
# ========================
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ========================
# Load Trained Model
# ========================
device = torch.device("cpu")

model = models.resnet18(pretrained=False)
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, 5)  # 5 classes

# Load your trained model
model.load_state_dict(torch.load(r"C:\Users\DELL\Desktop\3-1\dsp_cbp\mango_model_cpu.pth", map_location=device))
model.eval()
model = model.to(device)

# ========================
# Class Labels
# ========================
classes = ['Alternaria', 'Anthracnose', 'Black Mould Rot', 'Healthy', 'Stem end Rot']

# ========================
# Disease Info (Suggestions & Fertilizers)
# ========================
disease_info = {
    'Alternaria': {
        'description': "Alternaria rot appears as dark brown or black spots on mango fruit. It spreads rapidly in humid conditions.",
        'suggestions': [
            "Remove and destroy infected fruits.",
            "Avoid overhead irrigation and maintain dry canopy.",
            "Spray with copper oxychloride (0.25%) or Mancozeb (0.2%)."
        ],
        'fertilizer': "Use a balanced NPK fertilizer (10:10:10) and avoid excessive nitrogen that promotes fungal growth."
    },
    'Anthracnose': {
        'description': "Anthracnose causes dark, sunken lesions on mango fruits, flowers, and leaves.",
        'suggestions': [
            "Prune infected branches and burn affected parts.",
            "Apply preventive sprays of Carbendazim (0.1%) or Copper-based fungicides.",
            "Ensure proper field sanitation and spacing for air circulation."
        ],
        'fertilizer': "Supplement with Potassium (K) to strengthen resistance and apply micronutrients like Zinc and Boron."
    },
    'Black Mould Rot': {
        'description': "Caused by Aspergillus niger; black mold develops on damaged fruit skin, especially during storage.",
        'suggestions': [
            "Handle fruits carefully to prevent injury.",
            "Ensure proper ventilation during storage.",
            "Dip harvested fruits in hot water (52°C for 5 minutes) before storage."
        ],
        'fertilizer': "Maintain Calcium and Magnesium balance to reduce post-harvest susceptibility."
    },
    'Healthy': {
        'description': "Your mango fruit looks healthy with no visible signs of disease!",
        'suggestions': [
            "Continue maintaining good orchard hygiene.",
            "Use organic compost or vermicompost regularly.",
            "Monitor regularly for early signs of disease."
        ],
        'fertilizer': "Apply organic manure and balanced NPK fertilizer (12:12:12) every few months."
    },
    'Stem end Rot': {
        'description': "This disease starts at the stem end and causes dark brown rot that progresses internally.",
        'suggestions': [
            "Harvest fruits with short pedicels and treat stems with fungicide immediately.",
            "Avoid harvesting during wet weather.",
            "Use Thiophanate-methyl or Carbendazim sprays before harvest."
        ],
        'fertilizer': "Provide Calcium Nitrate (CaNO3) foliar spray to strengthen fruit skin and reduce rot risk."
    }
}

# ========================
# Image Transform
# ========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ========================
# Routes
# ========================
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    filename = None
    info = None

    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            return render_template('index.html', prediction="No file selected")

        filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filename)

        image = Image.open(filename).convert('RGB')
        image = transform(image).unsqueeze(0).to(device)
        output = model(image)
        _, pred = torch.max(output, 1)
        prediction = classes[pred.item()]
        info = disease_info[prediction]

    return render_template('index.html', prediction=prediction, filename=filename, info=info)

# ========================
# Run Flask App
# ========================
if __name__ == '__main__':
    app.run(debug=True)
