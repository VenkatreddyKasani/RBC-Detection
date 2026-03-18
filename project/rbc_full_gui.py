import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import os
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==============================
# GLOBAL VARIABLES
# ==============================
dataset_path = ""
categories = []
X = []
Y = []
x_train = x_test = y_train = y_test = None
model = None
IMAGE_SIZE = 64
MODEL_FILE = "rbc_model.pkl"
CATEGORIES_FILE = "categories.pkl"

# ==============================
# GUI THEME SETUP
# ==============================
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# Custom Colors
BG_COLOR = "#0F172A"
SIDEBAR_COLOR = "#1E293B"
ACCENT_COLOR = "#38BDF8"
CARD_COLOR = "#1E293B"
TEXT_COLOR = "#F1F5F9"
LOG_BG = "#0B1120"
LOG_FG = "#38BDF8"

FONT_MAIN = ("Inter", 13)
FONT_TITLE = ("Inter", 22, "bold")
FONT_SUBTITLE = ("Inter", 12, "italic")
FONT_BTN = ("Inter", 14, "bold")
FONT_LOG = ("Consolas", 12)

# ==============================
# FEATURE EXTRACTION
# ==============================
def extract_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

# ==============================
# MAIN APP CLASS
# ==============================
class RBCApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI-Based RBC Infection Detection")
        self.geometry("1200x800")
        self.configure(fg_color=BG_COLOR)
        
        # Grid layout (1x2)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        self._create_sidebar()
        self._create_main_content()
        self._load_existing_model()
        
    def _create_sidebar(self):
        # Sidebar Frame
        self.sidebar_frame = ctk.CTkFrame(self, width=320, corner_radius=0, fg_color=SIDEBAR_COLOR)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(7, weight=1) # Spacer before exit

        # Title Group
        title_lbl = ctk.CTkLabel(self.sidebar_frame, text="RBC Classifier", text_color=ACCENT_COLOR, font=FONT_TITLE)
        title_lbl.grid(row=0, column=0, padx=20, pady=(40, 5))
        
        subtitle_lbl = ctk.CTkLabel(self.sidebar_frame, text="AI Pathologist Model", text_color="#94A3B8", font=FONT_SUBTITLE)
        subtitle_lbl.grid(row=1, column=0, padx=20, pady=(0, 40))

        # Action Buttons
        self._create_button("📁  1. Upload Dataset", self.upload_dataset, 2)
        self._create_button("⚙️  2. Process Images", self.image_processing, 3)
        self._create_button("✂️  3. Split Dataset", self.dataset_split, 4)
        self._create_button("🧠  4. Train Model", self.train_model, 5)
        self._create_button("🔍  5. Predict Image", self.predict_image, 6)

        # Exit Button
        exit_btn = ctk.CTkButton(self.sidebar_frame, text="Exit Application", command=self.destroy,
                                 fg_color="#E11D48", hover_color="#BE123C", text_color="#FFFFFF",
                                 font=FONT_BTN, height=45, corner_radius=10)
        exit_btn.grid(row=8, column=0, padx=30, pady=30, sticky="ew")
        
    def _create_button(self, text, command, row):
        btn = ctk.CTkButton(self.sidebar_frame, text=text, command=command, 
                            fg_color="#334155", hover_color=ACCENT_COLOR, text_color=TEXT_COLOR,
                            font=FONT_BTN, height=45, corner_radius=10, anchor="w")
        btn.grid(row=row, column=0, padx=30, pady=10, sticky="ew")

    def _create_main_content(self):
        # Main Frame inside the window
        main_frame = ctk.CTkFrame(self, fg_color=BG_COLOR, corner_radius=0)
        main_frame.grid(row=0, column=1, sticky="nsew", padx=30, pady=30)
        
        main_frame.grid_rowconfigure(1, weight=5)
        main_frame.grid_rowconfigure(3, weight=3)
        main_frame.grid_columnconfigure(0, weight=1)

        # --- Top Section: Image Preview ---
        lbl_preview_title = ctk.CTkLabel(main_frame, text="Prediction Viewer", text_color=ACCENT_COLOR, font=("Inter", 18, "bold"))
        lbl_preview_title.grid(row=0, column=0, sticky="w", pady=(0, 15))
        
        self.preview_card = ctk.CTkFrame(main_frame, fg_color=CARD_COLOR, corner_radius=15)
        self.preview_card.grid(row=1, column=0, sticky="nsew", pady=(0, 30))
        self.preview_card.grid_columnconfigure(0, weight=1)
        self.preview_card.grid_rowconfigure(0, weight=1)
        
        self.img_label = ctk.CTkLabel(self.preview_card, text="", corner_radius=10)
        self.img_label.grid(row=0, column=0, pady=(20, 5))
        
        self.result_label = ctk.CTkLabel(self.preview_card, text="No active prediction", text_color="#94A3B8", font=("Inter", 20, "bold"))
        self.result_label.grid(row=1, column=0, pady=(5, 20))

        # --- Bottom Section: System Logs ---
        lbl_log_title = ctk.CTkLabel(main_frame, text="Activity Logs", text_color=ACCENT_COLOR, font=("Inter", 18, "bold"))
        lbl_log_title.grid(row=2, column=0, sticky="w", pady=(0, 15))
        
        log_card = ctk.CTkFrame(main_frame, fg_color=CARD_COLOR, corner_radius=15)
        log_card.grid(row=3, column=0, sticky="nsew")
        log_card.grid_columnconfigure(0, weight=1)
        log_card.grid_rowconfigure(0, weight=1)
        
        self.log_text = ctk.CTkTextbox(log_card, fg_color=LOG_BG, text_color=LOG_FG, font=FONT_LOG, corner_radius=10, wrap="word")
        self.log_text.grid(row=0, column=0, sticky="nsew", padx=15, pady=15)
        
        self.log("▶ System Initialized.")
        self.log("▶ Please upload dataset or run a prediction.")

    def log(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.update_idletasks()

    def display_preview_image(self, cv_img, label="", confidence=""):
        img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        # We will use CTkImage to properly scale and display it with sharp quality
        my_image = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(300, 300))
        
        self.img_label.configure(image=my_image)
        
        if label:
            self.result_label.configure(text=f"Class: {label}  |  Confidence: {confidence}%", text_color=ACCENT_COLOR)
        else:
            self.result_label.configure(text="Sample Ready", text_color=TEXT_COLOR)

    def _load_existing_model(self):
        global model, categories
        self.log("▶ Checking for previously saved models...")
        if os.path.exists(MODEL_FILE):
            try:
                model = joblib.load(MODEL_FILE)
                if os.path.exists(CATEGORIES_FILE):
                    categories = joblib.load(CATEGORIES_FILE)
                    self.log(f"✅ Loaded active model with categories: {categories}")
                else:
                    self.log("✅ Loaded model (Classes unknown - please load dataset manually).")
            except Exception as e:
                self.log(f"⚠ Warning: Failed to load saved model: {str(e)}")
        else:
            self.log("▶ No saved model found. Ready to train.")

    # ==============================
    # APPLICATION LOGIC
    # ==============================
    def upload_dataset(self):
        global dataset_path, categories

        dataset_path = filedialog.askdirectory(title="Select Dataset Folder")
        if not dataset_path:
            return

        try:
            categories = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
            self.log(f"\n✅ Dataset Folder Selected: {dataset_path}")
            self.log(f"   Classes found: {categories}")
        except Exception as e:
            self.log(f"❌ Error loading dataset: {str(e)}")

    def image_processing(self):
        global X, Y

        if not dataset_path:
            self.log("⚠ Please upload dataset first.")
            messagebox.showwarning("Requirements missing", "Please upload dataset first.")
            return

        self.log("\n⏳ Beginning Feature Extraction...")
        X, Y = [], []
        processed_count = 0

        for category in categories:
            folder = os.path.join(dataset_path, category)
            label = categories.index(category)

            for img_name in os.listdir(folder):
                path = os.path.join(folder, img_name)
                try:
                    img = cv2.imread(path)
                    if img is None:
                        continue
                    
                    img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                    features = extract_features(img_resized)

                    X.append(features)
                    Y.append(label)
                    processed_count += 1
                    
                    if processed_count % 500 == 0:
                        self.log(f"   ... Processed {processed_count} images.")
                        self.update_idletasks()
                        
                except Exception as e:
                    continue

        X = np.array(X)
        Y = np.array(Y)

        self.log(f"✅ Feature Extraction Complete. Total Processed: {processed_count}")

    def dataset_split(self):
        global x_train, x_test, y_train, y_test

        if len(X) == 0:
            self.log("⚠ No features available. Please process images first.")
            messagebox.showwarning("Requirements missing", "Please process images first.")
            return

        self.log("\n⏳ Splitting dataset into Training and Testing sets...")
        x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

        self.log("✅ Dataset Split Completed!")
        self.log(f"   Training Data Base: {len(x_train)} samples")
        self.log(f"   Testing Data Base : {len(x_test)} samples")

    def train_model(self):
        global model

        if x_train is None:
            self.log("⚠ Dataset not split. Please split dataset first.")
            messagebox.showwarning("Requirements missing", "Please split the dataset first.")
            return

        self.log("\n⏳ Training RandomForest Model... (Hold on)")
        self.update_idletasks() # Refresh UI before long operation

        model = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42)
        model.fit(x_train, y_train)

        joblib.dump(model, MODEL_FILE)
        if categories:
            joblib.dump(categories, CATEGORIES_FILE)
            
        self.log("✅ Model Trained Successfully and saved context.")
        self.evaluate_model()

    def evaluate_model(self):
        self.log("\n⏳ Evaluating Model on test data...")
        y_pred = model.predict(x_test)
        acc = accuracy_score(y_test, y_pred) * 100
        
        self.log(f"🎯 Achievement -> Model Accuracy: {acc:.2f}%")
        self.log("\n📊 Detailed Classification Report:\n" + classification_report(y_test, y_pred, target_names=categories if len(categories) > 0 else None))

        # Render Confusion matrix in different window
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(7, 6))
        
        # Set dark theme for matplotlib to match the UI!
        plt.style.use("dark_background")
        
        plt.imshow(cm, cmap="Blues")
        plt.title("Test Data Confusion Matrix", fontsize=14, color='white')
        plt.colorbar()
        plt.xlabel("Predicted Classes", fontsize=12, color='white')
        plt.ylabel("Actual Classes", fontsize=12, color='white')
        
        if categories:
            plt.xticks(range(len(categories)), categories, rotation=45, color='white')
            plt.yticks(range(len(categories)), categories, color='white')
            
        plt.tight_layout()
        self.log("✅ Showing Confusion Matrix.")
        plt.show()

    def predict_image(self):
        global model, categories

        file_path = filedialog.askopenfilename(
            title="Locate Sample Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
        )

        if not file_path:
            return

        if model is None:
            self.log("⚠ Action Failed: Predictor engine not loaded.")
            messagebox.showerror("Engine Offline", "Train or load model & categories first.")
            return
            
        if not categories:
            if os.path.exists(CATEGORIES_FILE):
                categories = joblib.load(CATEGORIES_FILE)
            else:
                self.log("⚠ Categories missing. Context not available.")
                messagebox.showerror("Context Missing", "Cannot map predictions to categories without loading them.")
                return

        img = cv2.imread(file_path)
        if img is None:
            self.log("⚠ I/O Error: Unable to read the specified file.")
            messagebox.showerror("File Error", "Could not decipher the image map.")
            return

        # Prepare for prediction
        img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        features = extract_features(img_resized).reshape(1, -1)

        # Predict
        pred = model.predict(features)[0]
        prob = max(model.predict_proba(features)[0]) * 100
        
        if pred < len(categories):
            label = categories[pred]
        else:
            label = f"Class {pred}"

        self.log(f"\n🔍 [PREDICTION] Path: {os.path.basename(file_path)}")
        self.log(f"   Result: '{label}' -> Confidence: {prob:.2f}%")

        # Set image to UI viewer
        self.display_preview_image(img, label=label, confidence=f"{prob:.2f}")

if __name__ == "__main__":
    app = RBCApp()
    app.mainloop()