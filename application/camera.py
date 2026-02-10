import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
import time
import os

class MaskDetectionApp:
    def __init__(self, master):
        self.master = master
        master.title("Détection de Masque - Cadre Automatique")
        master.geometry("900x800")
        master.configure(bg="#f0f0f0")
        
        # Charger les ressources
        self.load_models()
        
        # Variables d'état
        self.predicted = False
        self.last_prediction_time = 0
        self.prediction_interval = 2  # secondes entre les prédictions
        self.detection_active = True
        self.save_images = False
        self.image_counter = 0
        self.save_dir = "captured_images"
        
        # Créer le dossier de sauvegarde si nécessaire
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        
        # Interface utilisateur
        self.create_widgets()
        
        # Démarrer le flux vidéo
        self.cap = cv2.VideoCapture(0)
        self.update_video_stream()
        
        # Détection de fermeture de la fenêtre
        master.protocol("WM_DELETE_WINDOW", self.on_close)

    def load_models(self):
        """Charge les modèles de détection"""
        try:
            # Charger le modèle de détection de masque
            self.model = load_model("application/mask_detector_resnet50.h5")
            self.class_names = ["Avec Masque", "Sans Masque"]
            
            # Charger le détecteur de visages
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        except Exception as e:
            print(f"Erreur lors du chargement des modèles: {e}")
            raise

    def create_widgets(self):
        """Crée l'interface utilisateur"""
        # Style
        style = ttk.Style()
        style.configure("TFrame", background="#f0f0f0")
        style.configure("TButton", font=("Arial", 10), padding=5)
        
        # Frame principal
        main_frame = ttk.Frame(self.master)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Titre
        title_label = tk.Label(
            main_frame, 
            text="Détection de Port de Masque", 
            bg="#f0f0f0", 
            font=("Arial", 18, "bold"),
            fg="#333333")
        title_label.pack(pady=(0, 10))
        
        # Instructions
        instruction_label = tk.Label(
            main_frame, 
            text="Placez votre visage dans le cadre pour l'analyse", 
            bg="#f0f0f0", 
            font=("Arial", 12))
        instruction_label.pack(pady=(0, 20))
        
        # Frame vidéo
        video_frame = ttk.Frame(main_frame)
        video_frame.pack()
        
        self.video_label = tk.Label(video_frame, bg="black")
        self.video_label.pack()
        
        # Frame des résultats
        result_frame = ttk.Frame(main_frame)
        result_frame.pack(fill=tk.X, pady=20)
        
        self.result = tk.Label(
            result_frame, 
            text="En attente de détection...", 
            bg="#f0f0f0", 
            font=("Arial", 16),
            fg="#555555")
        self.result.pack(side=tk.LEFT, expand=True)
        
        self.confidence_label = tk.Label(
            result_frame, 
            text="", 
            bg="#f0f0f0", 
            font=("Arial", 14))
        self.confidence_label.pack(side=tk.RIGHT)
        
        # Frame des contrôles
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=10)
        
        self.toggle_btn = ttk.Button(
            control_frame, 
            text="Pause Détection", 
            command=self.toggle_detection)
        self.toggle_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_btn = ttk.Button(
            control_frame, 
            text="Activer Sauvegarde", 
            command=self.toggle_save_images)
        self.save_btn.pack(side=tk.LEFT, padx=5)
        
        stats_frame = ttk.Frame(main_frame)
        stats_frame.pack(fill=tk.X)
        
        self.stats_label = tk.Label(
            stats_frame, 
            text="Visages détectés: 0 | Images sauvegardées: 0", 
            bg="#f0f0f0", 
            font=("Arial", 10))
        self.stats_label.pack()
        
        # Barre de statut
        self.status_bar = tk.Label(
            main_frame, 
            text="Prêt", 
            bg="#e0e0e0", 
            fg="#333333", 
            font=("Arial", 10),
            relief=tk.SUNKEN,
            anchor=tk.W)
        self.status_bar.pack(fill=tk.X, pady=(10, 0))

    def toggle_detection(self):
        """Active/désactive la détection des visages"""
        self.detection_active = not self.detection_active
        if self.detection_active:
            self.toggle_btn.config(text="Pause Détection")
            self.status_bar.config(text="Détection activée - Placez votre visage dans le cadre")
        else:
            self.toggle_btn.config(text="Activer Détection")
            self.status_bar.config(text="Détection en pause")
            self.result.config(text="Détection en pause", fg="#555555")
            self.confidence_label.config(text="")

    def toggle_save_images(self):
        """Active/désactive la sauvegarde des images"""
        self.save_images = not self.save_images
        if self.save_images:
            self.save_btn.config(text="Désactiver Sauvegarde")
            self.status_bar.config(text="Sauvegarde des images activée")
        else:
            self.save_btn.config(text="Activer Sauvegarde")
            self.status_bar.config(text="Sauvegarde des images désactivée")

    def update_video_stream(self):
        """Met à jour le flux vidéo en temps réel"""
        if self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)  # Miroir pour un effet plus naturel
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Dessiner le cadre de détection (plus visible)
                frame_height, frame_width = frame.shape[:2]
                box_x, box_y = int(frame_width * 0.3), int(frame_height * 0.2)
                box_w, box_h = int(frame_width * 0.4), int(frame_height * 0.5)
                
                # Cadre principal (orange épais)
                cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), 
                            (0, 165, 255), 4)
                
                # Cadre intérieur (blanc fin)
                inner_border = 10
                cv2.rectangle(frame, 
                            (box_x + inner_border, box_y + inner_border), 
                            (box_x + box_w - inner_border, box_y + box_h - inner_border),
                            (255, 255, 255), 1)
                
                # Texte d'instruction au-dessus du cadre
                cv2.putText(frame, "Placez votre visage ici", 
                          (box_x, box_y - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                
                # Détection si active
                if self.detection_active:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = self.face_cascade.detectMultiScale(
                        gray, 
                        scaleFactor=1.1, 
                        minNeighbors=5, 
                        minSize=(60, 60),
                        flags=cv2.CASCADE_SCALE_IMAGE
                    )
                    
                    face_count = 0
                    for (x, y, w, h) in faces:
                        face_count += 1
                        # Vérifier si le visage est dans la zone de détection
                        face_in_zone = (box_x < x < box_x + box_w - w and 
                                      box_y < y < box_y + box_h - h)
                        
                        # Dessiner le rectangle autour du visage
                        color = (0, 255, 0) if face_in_zone else (0, 0, 255)
                        thickness = 2
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
                        
                        # Prédiction si le visage est bien placé
                        if face_in_zone and w > 80 and h > 80:
                            current_time = time.time()
                            if current_time - self.last_prediction_time > self.prediction_interval:
                                self.last_prediction_time = current_time
                                self.capture_and_predict(frame, x, y, w, h)
                    
                    # Mettre à jour les statistiques
                    self.stats_label.config(text=f"Visages détectés: {face_count} | Images sauvegardées: {self.image_counter}")
                
                # Afficher l'image
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(image=img.resize((640, 480)))
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
        
        self.master.after(30, self.update_video_stream)

    def prepare_frame(self, frame):
        """Prépare l'image pour la prédiction"""
        img = cv2.resize(frame, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess_input(img)
        img = np.expand_dims(img, axis=0)
        return img

    def capture_and_predict(self, frame, x, y, w, h):
        """Capture et prédit si le masque est porté"""
        try:
            # Extraire le visage
            face_img = frame[y:y+h, x:x+w]
            
            # Sauvegarder l'image si activé
            if self.save_images:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(self.save_dir, f"face_{timestamp}_{self.image_counter}.jpg")
                cv2.imwrite(filename, cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR))
                self.image_counter += 1
                self.status_bar.config(text=f"Image sauvegardée: {filename}")
            
            # Prédiction
            image_for_pred = self.prepare_frame(face_img)
            prediction = self.model.predict(image_for_pred)
            index = np.argmax(prediction)
            label = self.class_names[index]
            confidence = prediction[0][index] * 100
            
            # Afficher les résultats
            self.show_result(label, confidence)
            
            # Mettre à jour la barre de statut
            self.status_bar.config(text=f"Dernière détection: {label} ({confidence:.1f}%) - Visage bien positionné")
            
        except Exception as e:
            print(f"Erreur lors de la prédiction: {e}")
            self.status_bar.config(text="Erreur lors de la détection")
            self.result.config(text="Erreur de détection", fg="orange")
            self.confidence_label.config(text="")

    def show_result(self, label, confidence):
        """Affiche le résultat de la détection"""
        color = "green" if "Avec" in label else "red"
        self.result.config(text=f"Résultat: {label}", fg=color)
        self.confidence_label.config(text=f"Confiance: {confidence:.1f}%", fg=color)

    def on_close(self):
        """Gère la fermeture de l'application"""
        if self.cap.isOpened():
            self.cap.release()
        self.master.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = MaskDetectionApp(root)
    root.mainloop()