import cv2
import os
import re
from deepface import DeepFace
from PIL import Image
import google.generativeai as genai
import json

genai.configure(api_key="AIzaSyBQ43z0bh5ktQdLWSkwW0a0dmbjJs8jPSo")  
gemini_model = genai.GenerativeModel("gemini-1.5-flash")


def convert_to_jpg(img_path):
    img = Image.open(img_path).convert("RGB")
    new_path = os.path.splitext(img_path)[0] + ".jpg"
    img.save(new_path, "JPEG")
    return new_path

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    enhanced = cv2.equalizeHist(denoised)
    final_img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return final_img


def detect_faces(img):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    face_imgs = []
    for (x, y, w, h) in faces:
        face_imgs.append((img[y:y+h, x:x+w], (x, y, w, h)))
    return face_imgs

def deepface_human_emotion(face_img, idx=0):
    try:
        temp_path = f"face_{idx}.jpg"
        cv2.imwrite(temp_path, face_img)
        result = DeepFace.analyze(temp_path, actions=['emotion'], enforce_detection=False)
        emotions = result[0]['emotion']
        dominant = result[0]['dominant_emotion'].capitalize()
        confidence = round(emotions[dominant.lower()], 2)
        return {"Entity": f"Face {idx+1}", "Emotion": dominant, "Intensity": f"{confidence}%"}
    except Exception as e:
        print("DeepFace error:", e)
        return None

def gemini_scene_emotion(img_path):
    img = Image.open(img_path)
    prompt = """
    You are an advanced multi-entity emotion recognition system.
    Analyze this image and detect all entities (humans, animals, groups).
    For EACH entity, provide ONLY the strongest/dominant emotion 
    with intensity (Mildly, Moderately, Strongly).

    Return strictly JSON in this format:
    [
      {"Entity": "Person 1", "Emotion": "Happy", "Intensity": "Strongly"},
      {"Entity": "Dog", "Emotion": "Sad", "Intensity": "Moderately"}
    ]
    """
    try:
        response = gemini_model.generate_content([prompt, img])
        text = response.text.strip()
        print("\n[DEBUG] Gemini raw output:", text)

        json_match = re.search(r'\[.*\]', text, re.DOTALL)
        if json_match:
            clean_json = json_match.group(0)
            return json.loads(clean_json)
        else:
            print("[WARN] Gemini did not return valid JSON.")
            return []
    except Exception as e:
        print("Gemini error:", e)
        return []


def parse_scene_emotion(scene_json):
    parsed = []
    emotion_count = {}
    intensity_weight = {"Mildly": 1, "Moderately": 2, "Strongly": 3}

    scene_data = scene_json if isinstance(scene_json, list) else []

    for entity in scene_data:
        name = entity.get("Entity", "Unknown")
        emo = entity.get("Emotion", "Neutral")
        inten = entity.get("Intensity", "Moderately")
        parsed.append({"Entity": name, "Emotion": emo, "Intensity": inten})
        emotion_count[emo] = emotion_count.get(emo, 0) + intensity_weight.get(inten, 2)

    overall_emotion = max(emotion_count, key=emotion_count.get) if emotion_count else "Neutral"
    return parsed, overall_emotion


def final_emotion(img_path, save_path="static/uploads/output.jpg"):
    img_path = convert_to_jpg(img_path)
    processed_img = preprocess_image(img_path)
    faces = detect_faces(processed_img)

    results_entities = []

    for idx, (face, (x, y, w, h)) in enumerate(faces):
        human_emotion = deepface_human_emotion(face, idx)
        if human_emotion:
            results_entities.append(human_emotion)
        cv2.rectangle(processed_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        if human_emotion:
            cv2.putText(processed_img, f"{human_emotion['Emotion']} ({human_emotion['Intensity']})",
                        (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    scene_emotion_raw = gemini_scene_emotion(img_path)
    print("[DEBUG] Scene Emotion Parsed:", scene_emotion_raw)

    scene_entities, overall_emotion = parse_scene_emotion(scene_emotion_raw)
    results_entities.extend(scene_entities)

    cv2.imwrite(save_path, processed_img)

    print("[DEBUG] Final Entities:", results_entities)
    print("[DEBUG] Overall Emotion:", overall_emotion)

    return results_entities, overall_emotion, save_path
