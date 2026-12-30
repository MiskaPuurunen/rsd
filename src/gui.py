""" simple GUI for the traffic sign recognition system (Tkinter)

    python src/gui.py

    1. "Load image"  choose a traffic sign photo (png / jpg / ppm ...)
    2. choose the model: CNN, SVM or both
    3. "Recognise"   shows the predicted sign and the three most likely classes with their confidence
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from predict import Recognizer


class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Traffic Sign Recognition (GTSRB)")
        self.geometry("620x700")
        self.image = None
        self.rec = Recognizer()
        models = self.rec.available()

        top = ttk.Frame(self)
        top.pack(pady=10)
        ttk.Button(top, text="Load image...", command=self.load).pack(side="left", padx=6)

        self.choice = tk.StringVar(value="both" if len(models) > 1 else (models[0] if models else ""))
        options = [("CNN", "cnn"), ("SVM", "svm"), ("Both", "both")]
        for text, value in options:
            ok = value in models or (value == "both" and len(models) > 1)
            ttk.Radiobutton(top, text=text, value=value, variable=self.choice,
                            state="normal" if ok else "disabled").pack(side="left", padx=4)
        ttk.Button(top, text="Recognise", command=self.run).pack(side="left", padx=6)

        self.preview = tk.Label(self, text="no image loaded", bg="#dddddd", width=40, height=14)
        self.preview.pack(pady=8)
        self.results = ttk.Frame(self)
        self.results.pack(fill="both", expand=True, padx=14)
        if not models:
            messagebox.showwarning("No model", "No trained model found. Train the CNN / SVM first (see README).")

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.ppm *.bmp"), ("All", "*.*")])
        if not path:
            return
        self.image = Image.open(path).convert("RGB")
        shown = ImageTk.PhotoImage(self.image.resize((256, 256)))
        self.preview.configure(image=shown, text="", width=256, height=256)
        self.preview.image = shown
        for w in self.results.winfo_children():
            w.destroy()

    def run(self):
        if self.image is None:
            messagebox.showinfo("No image", "Please load an image first.")
            return
        for w in self.results.winfo_children():
            w.destroy()
        names = self.rec.available() if self.choice.get() == "both" else [self.choice.get()]
        for name in names:
            top3 = self.rec.predict(self.image, name, k=3)
            box = ttk.LabelFrame(self.results, text=f"{name.upper()} prediction")
            box.pack(fill="x", pady=6)
            ttk.Label(box, text=f"{top3[0][1]}  ({top3[0][2]:.1%})", font=("Arial", 14, "bold")).pack(anchor="w", padx=8, pady=4)
            for cid, cname, prob in top3:
                row = ttk.Frame(box)
                row.pack(fill="x", padx=8, pady=1)
                ttk.Label(row, text=f"{cid:>2}  {cname}", width=42).pack(side="left")
                ttk.Progressbar(row, maximum=1.0, value=prob, length=110).pack(side="left", padx=4)
                ttk.Label(row, text=f"{prob:.1%}", width=7).pack(side="left")


if __name__ == "__main__":
    App().mainloop()
