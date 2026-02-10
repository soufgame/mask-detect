import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
import os

class ModernMaskDetector:
    def __init__(self, master):
        self.master = master
        master.title("Détecteur de Masque Facial")
        master.geometry("800x700")
        master.configure(bg="#f5f5f5")
        
        # Définir les couleurs et polices
        self.colors = {
            "primary": "#3498db",
            "secondary": "#2c3e50",
            "success": "#2ecc71",
            "danger": "#e74c3c",
            "light": "#ecf0f1",
            "dark": "#34495e",
            "background": "#f5f5f5"
        }
        
        self.title_font = ("Helvetica", 22, "bold")
        self.header_font = ("Helvetica", 16, "bold")
        self.text_font = ("Helvetica", 12)
        self.button_font = ("Helvetica", 11, "bold")
        
        # Charger le modèle
        try:
            model_path = "application/mask_detector_resnet50.h5"
            if os.path.exists(model_path):
                self.model = load_model(model_path)
                self.class_names = ["Avec Masque", "Sans Masque"]
                self.model_loaded = True
            else:
                self.model_loaded = False
        except:
            self.model_loaded = False
        
        # Créer les widgets
        self.create_widgets()
        
        # Variables
        self.current_image_path = None
        
    def create_widgets(self):
        # Frame principal
        main_frame = tk.Frame(self.master, bg=self.colors["background"])
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Titre
        title_label = tk.Label(
            main_frame,
            text="Détecteur de Masque Facial",
            font=self.title_font,
            fg=self.colors["secondary"],
            bg=self.colors["background"]
        )
        title_label.pack(pady=(0, 20))
        
        # Frame pour l'image et les informations
        content_frame = tk.Frame(main_frame, bg=self.colors["background"])
        content_frame.pack(fill="both", expand=True)
        
        # Frame gauche (image)
        left_frame = tk.Frame(content_frame, bg=self.colors["background"])
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        image_frame = tk.Frame(
            left_frame,
            bg=self.colors["light"],
            highlightbackground=self.colors["secondary"],
            highlightthickness=1
        )
        image_frame.pack(fill="both", expand=True, pady=10)
        
        # Canvas pour l'image
        self.canvas = tk.Canvas(
            image_frame,
            width=500,
            height=400,
            bg=self.colors["light"],
            highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Message initial du canvas
        self.canvas_placeholder = self.canvas.create_text(
            250, 200,
            text="Aucune image sélectionnée",
            font=self.header_font,
            fill=self.colors["secondary"]
        )
        
        # Frame droite (résultats)
        right_frame = tk.Frame(content_frame, bg=self.colors["background"])
        right_frame.pack(side="right", fill="both", padx=(10, 0))
        
        # Section des résultats
        results_frame = tk.LabelFrame(
            right_frame,
            text="Résultats",
            font=self.header_font,
            bg=self.colors["background"],
            fg=self.colors["secondary"],
            padx=15,
            pady=15
        )
        results_frame.pack(fill="both", expand=True)
        
        # Résultat principal
        self.result_frame = tk.Frame(results_frame, bg=self.colors["light"], pady=15)
        self.result_frame.pack(fill="x", pady=(10, 20))
        
        self.result_label = tk.Label(
            self.result_frame,
            text="En attente d'analyse",
            font=self.header_font,
            bg=self.colors["light"],
            fg=self.colors["secondary"]
        )
        self.result_label.pack()
        
        # Confiance
        confidence_frame = tk.Frame(results_frame, bg=self.colors["background"])
        confidence_frame.pack(fill="x", pady=5)
        
        tk.Label(
            confidence_frame,
            text="Niveau de confiance:",
            font=self.text_font,
            bg=self.colors["background"],
            fg=self.colors["secondary"]
        ).pack(anchor="w")
        
        self.confidence_value = tk.Label(
            confidence_frame,
            text="0%",
            font=self.text_font,
            bg=self.colors["background"],
            fg=self.colors["primary"]
        )
        self.confidence_value.pack(anchor="w")
        
        # Barre de progression stylisée
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(
            results_frame,
            orient="horizontal",
            length=200,
            mode="determinate",
            variable=self.progress_var
        )
        self.progress.pack(fill="x", pady=10)
        
        # Style personnalisé pour la barre de progression
        style = ttk.Style()
        style.configure("TProgressbar", thickness=20, troughcolor=self.colors["light"])
        
        # Boutons en bas
        button_frame = tk.Frame(main_frame, bg=self.colors["background"])
        button_frame.pack(fill="x", pady=(20, 0))
        
        # Bouton pour charger une image
        self.load_button = tk.Button(
            button_frame,
            text="Choisir une image",
            font=self.button_font,
            bg=self.colors["primary"],
            fg="white",
            activebackground=self.colors["secondary"],
            activeforeground="white",
            padx=15,
            pady=8,
            relief=tk.FLAT,
            command=self.load_image
        )
        self.load_button.pack(side="left", padx=(0, 10))
        
        # Bouton pour réinitialiser
        self.reset_button = tk.Button(
            button_frame,
            text="Réinitialiser",
            font=self.button_font,
            bg=self.colors["secondary"],
            fg="white",
            activebackground=self.colors["dark"],
            activeforeground="white",
            padx=15,
            pady=8,
            relief=tk.FLAT,
            command=self.reset
        )
        self.reset_button.pack(side="left")
        
        # Message d'erreur pour le modèle
        if not self.model_loaded:
            error_frame = tk.Frame(main_frame, bg=self.colors["danger"], pady=10)
            error_frame.pack(fill="x", pady=(20, 0))
            
            error_msg = tk.Label(
                error_frame,
                text="Erreur: Modèle non trouvé. Veuillez vérifier le fichier 'mask_detector_resnet50.h5'",
                font=self.text_font,
                fg="white",
                bg=self.colors["danger"]
            )
            error_msg.pack()
    
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Sélectionnez une image",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("PNG", "*.png"),
                ("Tous les fichiers", "*.*")
            ]
        )
        
        if not file_path:
            return
            
        self.current_image_path = file_path
        
        # Afficher l'image
        img = Image.open(file_path)
        
        # Calculer les dimensions pour préserver le ratio d'aspect
        width, height = img.size
        canvas_width = 480
        canvas_height = 380
        
        ratio = min(canvas_width/width, canvas_height/height)
        new_width = int(width * ratio)
        new_height = int(height * ratio)
        
        img = img.resize((new_width, new_height), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        
        # Effacer le canvas et afficher l'image
        self.canvas.delete("all")
        self.canvas.config(width=new_width, height=new_height)
        self.canvas.create_image(new_width//2, new_height//2, image=photo)
        self.canvas.image = photo  # Garder une référence
        
        # Faire la prédiction si le modèle est chargé
        if self.model_loaded:
            self.predict_image(file_path)
        else:
            self.result_label.config(
                text="Modèle non chargé",
                fg="white",
                bg=self.colors["danger"]
            )
    
    def predict_image(self, img_path):
        # Préparer l'image pour la prédiction
        image = self.prepare_image(img_path)
        
        # Animation de chargement
        self.result_label.config(
            text="Analyse en cours...",
            fg=self.colors["primary"],
            bg=self.colors["light"]
        )
        self.master.update()
        
        # Prédiction
        prediction = self.model.predict(image)
        index = np.argmax(prediction)
        label = self.class_names[index]
        confidence = prediction[0][index] * 100
        
        # Mise à jour de l'interface avec les résultats
        if label == "Avec Masque":
            result_color = self.colors["success"]
        else:
            result_color = self.colors["danger"]
            
        # Mettre à jour le résultat
        self.result_frame.config(bg=result_color)
        self.result_label.config(
            text=label,
            fg="white",
            bg=result_color
        )
        
        # Mettre à jour la confiance
        self.confidence_value.config(text=f"{confidence:.1f}%")
        self.progress_var.set(confidence)
        
        # Changer la couleur de la barre de progression
        style = ttk.Style()
        if label == "Avec Masque":
            style.configure("TProgressbar", background=self.colors["success"])
        else:
            style.configure("TProgressbar", background=self.colors["danger"])
    
    def prepare_image(self, img_path):
        img = cv2.imread(img_path)
        img = cv2.resize(img, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess_input(img)
        return np.expand_dims(img, axis=0)
    
    def reset(self):
        # Réinitialiser le canvas
        self.canvas.delete("all")
        self.canvas.config(width=500, height=400)
        self.canvas_placeholder = self.canvas.create_text(
            250, 200,
            text="Aucune image sélectionnée",
            font=self.header_font,
            fill=self.colors["secondary"]
        )
        
        # Réinitialiser les résultats
        self.result_frame.config(bg=self.colors["light"])
        self.result_label.config(
            text="En attente d'analyse",
            bg=self.colors["light"],
            fg=self.colors["secondary"]
        )
        self.confidence_value.config(text="0%")
        self.progress_var.set(0)
        
        # Réinitialiser le chemin de l'image
        self.current_image_path = None

if __name__ == "__main__":
    root = tk.Tk()
    app = ModernMaskDetector(root)
    root.mainloop()