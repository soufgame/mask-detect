import streamlit as st
import numpy as np
from PIL import Image
import cv2
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# Configuration de la page
st.set_page_config(
    page_title="Détection de Masque - IA Santé",
    page_icon="😷",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Styles CSS personnalisés
st.markdown("""
<style>
    .main-header {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #1E88E5;
        text-align: center;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #757575;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .result-container {
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 2rem 0;
    }
    .with-mask {
        background-color: #E8F5E9;
        border-left: 5px solid #4CAF50;
    }
    .without-mask {
        background-color: #FFEBEE;
        border-left: 5px solid #F44336;
    }
    .stProgress .st-bo {
        background-color: #1E88E5;
    }
    .upload-section {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 2rem;
        background-color: #F5F7FA;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .info-box {
        padding: 1rem;
        background-color: #E3F2FD;
        border-radius: 5px;
        margin-bottom: 1rem;
    }
    .divider {
        height: 1px;
        background-color: #E0E0E0;
        margin: 2rem 0;
    }
    .footer {
        text-align: center;
        color: #9E9E9E;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #E0E0E0;
    }
    .stButton>button {
        background-color: #1E88E5;
        color: white;
        border-radius: 50px;
        padding: 0.5rem 2rem;
        font-weight: 500;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #1565C0;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# Chargement du modèle
@st.cache_resource
def load_mask_model():
    model = load_model("application/mask_detector_resnet50.h5")
    return model

# Prétraitement de l'image
def preprocess_image(img):
    img = img.resize((224, 224))
    img_array = np.array(img)
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    img_array = preprocess_input(img_array)
    return np.expand_dims(img_array, axis=0)

# Fonction pour l'animation de chargement
def loading_animation():
    progress_bar = st.progress(0)
    for i in range(100):
        time.sleep(0.01)
        progress_bar.progress(i + 1)
    progress_bar.empty()

# Interface utilisateur
st.markdown('<h1 class="main-header">😷 Détection de Masque Facial</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analysez si une personne porte un masque facial avec notre IA</p>', unsafe_allow_html=True)

# Sidebar avec informations
with st.sidebar:
    st.image("https://coronavirus.dc.gov/sites/default/files/dc/sites/coronavirus/page_content/images/DCH_COVID19_mask_guidance_04.27.2022.png", width=200)
    st.markdown("## À propos")
    st.markdown("""
    Cette application utilise un modèle ResNet50 entraîné pour détecter si une personne porte un masque facial.
    
    **Comment ça fonctionne:**
    1. Téléversez une image claire du visage
    2. Cliquez sur "Analyser l'image"
    3. Obtenez un résultat instantané
    """)
    
    st.markdown("## Informations")
    st.markdown("""
    <div class="info-box">
        Le port du masque reste recommandé dans certains environnements pour limiter la propagation des virus respiratoires.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Confidentialité")
    st.markdown("Les images téléversées ne sont pas stockées et sont supprimées après l'analyse.")

# Zone principale
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# Explication de l'outil
col1, col2 = st.columns([3, 2])
with col1:
    st.markdown("""
    ### Comment utiliser cet outil
    
    Cet outil d'IA analyse les images pour détecter si une personne porte correctement un masque facial.
    
    Vous pouvez téléverser une photo de votre choix ci-dessous et le modèle analysera
    instantanément si la personne porte un masque et avec quelle probabilité.
    
    Pour de meilleurs résultats, assurez-vous que:
    - L'image est bien éclairée
    - Le visage est clairement visible
    - La personne fait face à la caméra
    """)
    
with col2:
    st.image("https://www.who.int/images/default-source/health-topics/coronavirus/masks/masks-2.tmb-1920v.jpg", width=250)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# Section de téléversement
st.markdown('<div class="upload-section">', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choisir une image", type=["jpg", "jpeg", "png"])
st.markdown('</div>', unsafe_allow_html=True)

# Initialisation de variables d'état
if 'processed' not in st.session_state:
    st.session_state.processed = False
if 'result' not in st.session_state:
    st.session_state.result = None

# Traitement de l'image
if uploaded_file is not None:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Image téléversée', use_column_width=True)
    
    with col2:
        if st.button("🔍 Analyser l'image"):
            # Animation de chargement
            with st.spinner("Analyse en cours..."):
                loading_animation()
                
                # Traitement de l'image
                try:
                    model = load_mask_model()
                    processed = preprocess_image(image)
                    prediction = model.predict(processed)
                    idx = np.argmax(prediction)
                    label = "With Mask" if idx == 0 else "Without Mask"
                    confidence = prediction[0][idx] * 100
                    
                    # Stockage du résultat
                    st.session_state.result = {
                        "label": label,
                        "confidence": confidence
                    }
                    st.session_state.processed = True
                    
                except Exception as e:
                    st.error(f"Une erreur s'est produite: {e}")
        
        # Affichage d'un conseil
        st.markdown("""
        ℹ️ **Conseil**: Pour des résultats optimaux, assurez-vous que le visage est bien éclairé et 
        orienté vers la caméra.
        """)
    
    # Affichage du résultat
    if st.session_state.processed and st.session_state.result:
        result = st.session_state.result
        label = result["label"]
        confidence = result["confidence"]
        
        if label == "With Mask":
            st.markdown(f"""
            <div class="result-container with-mask">
                <h2>✅ Masque détecté</h2>
                <p>La personne porte un masque facial avec une probabilité de <b>{confidence:.2f}%</b>.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-container without-mask">
                <h2>❌ Pas de masque détecté</h2>
                <p>La personne ne porte pas de masque facial avec une probabilité de <b>{confidence:.2f}%</b>.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Graphique de confiance
        st.markdown("### Niveau de confiance")
        st.progress(int(confidence)/100)
        
        # Recommandations
        st.markdown("### Recommandations")
        if label == "With Mask":
            st.success("✅ Port de masque correct détecté. Continuez de respecter les mesures sanitaires.")
        else:
            st.warning("⚠️ Pas de masque détecté. Le port du masque peut être recommandé dans certains environnements.")

# Pied de page
st.markdown('<div class="footer">Développé avec ❤️ pour la santé publique | © 2025</div>', unsafe_allow_html=True)