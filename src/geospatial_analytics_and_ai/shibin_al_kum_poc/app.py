import os
import glob
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import rasterio
import torch
import torch.nn as nn
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# =====================================================================
# 1. معمارية الموديل الحقيقية (مطابقة 100% لملف الأوزان المدرَّب)
# =====================================================================
class ConvLSTMCell(nn.Module):
    """
    خلية ConvLSTM: تدمج الخصائص المكانية (Convolutional) مع الذاكرة الزمنية (LSTM).
    هذه هي المعمارية التي دُرِّب عليها الموديل فعلياً.
    """
    def __init__(self, input_dim, hidden_dim, kernel_size=(3, 3), bias=True):
        super(ConvLSTMCell, self).__init__()
        self.hidden_dim = hidden_dim
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=bias
        )

    def forward(self, x_t, h_prev, c_prev):
        combined = torch.cat([x_t, h_prev], dim=1)
        cc = self.conv(combined)
        ci, cf, co, cg = torch.split(cc, self.hidden_dim, dim=1)
        i = torch.sigmoid(ci)
        f = torch.sigmoid(cf)
        o = torch.sigmoid(co)
        g = torch.tanh(cg)
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class SpatiotemporalUNet(nn.Module):
    """
    الموديل الكامل: يُمرر 4 مشاهد متتالية عبر ConvLSTM، ثم يُخرج خريطة تصنيف.
    Input:  (Batch, Seq_Len=4, Channels=1, H, W)
    Output: (Batch, Num_Classes=6, H, W)
    """
    def __init__(self, in_channels=1, num_classes=6):
        super(SpatiotemporalUNet, self).__init__()
        self.convlstm = ConvLSTMCell(input_dim=in_channels, hidden_dim=32, kernel_size=(3, 3))
        self.final_conv = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        B, T, C, H, W = x.size()
        h = torch.zeros(B, 32, H, W, device=x.device)
        c = torch.zeros(B, 32, H, W, device=x.device)
        for t in range(T):
            h, c = self.convlstm(x[:, t], h, c)
        return self.final_conv(h)


# =====================================================================
# 2. الألوان والفئات
# =====================================================================
CLASS_NAMES = [
    "Nodata / Outside ROI",
    "Water",
    "Vegetation",
    "Built-up / Urban",
    "Bare Land / Desert",
    "Snow & Ice"
]
CLASS_COLORS = ["#1a1a2e", "#0077be", "#2ca02c", "#d62728", "#e9c46a", "#00f5d4"]
CMAP_LC = mcolors.ListedColormap(CLASS_COLORS)
CMAP_MATCH = mcolors.ListedColormap(["#f38ba8", "#a6e3a1"])  # أحمر=خطأ، أخضر=صح

# =====================================================================
# 3. كلاس ال GUI
# =====================================================================
class LandCoverApp:
    SEQ_LEN = 4  # عدد المشاهد المدخلة للموديل

    def __init__(self, root):
        self.root = root
        self.root.title("Land Cover Prediction System | ConvLSTM + UNet")
        self.root.state("zoomed")
        self.root.configure(bg="#0f0f17")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.all_files = []        # كل الملفات مرتبة زمنياً
        self.test_files = []       # ملفات 2025 و 2026 (التي لم يُدرَّب عليها)
        self.predicted_mask = None
        self.actual_mask = None
        self.last_meta = None

        self.MODEL_PATH = "spatiotemporal_unet_land_cover.pth"
        self.DATA_DIR = "PoC Export"

        self._build_ui()
        self._initialize()

    # ------------------------------------------------------------------
    # بناء واجهة المستخدم
    # ------------------------------------------------------------------
    def _build_ui(self):
        # ---- TopBar ----
        topbar = tk.Frame(self.root, bg="#11111b", height=55)
        topbar.pack(fill=tk.X)
        topbar.pack_propagate(False)

        tk.Label(
            topbar,
            text="⬡  Land Cover Prediction & Change Detection",
            font=("Segoe UI", 15, "bold"),
            fg="#cdd6f4", bg="#11111b"
        ).pack(side=tk.LEFT, padx=20, pady=10)

        self.lbl_device = tk.Label(
            topbar, text=f"Device: {str(self.device).upper()}",
            font=("Consolas", 9, "bold"),
            fg="#11111b", bg="#f9e2af", padx=8, pady=3
        )
        self.lbl_device.pack(side=tk.RIGHT, padx=15, pady=12)

        self.lbl_status = tk.Label(
            topbar, text="⏳ Initializing...",
            font=("Segoe UI", 10), fg="#f9e2af", bg="#11111b"
        )
        self.lbl_status.pack(side=tk.RIGHT, padx=5)

        # ---- Main layout ----
        body = tk.Frame(self.root, bg="#0f0f17")
        body.pack(fill=tk.BOTH, expand=True)

        # Sidebar
        sidebar = tk.Frame(body, bg="#12121f", width=360)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 2))
        sidebar.pack_propagate(False)

        # Plot area
        self.plot_area = tk.Frame(body, bg="#0f0f17")
        self.plot_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self._build_sidebar(sidebar)
        self._build_plot()

    def _section(self, parent, title):
        f = tk.LabelFrame(
            parent, text=f" {title} ",
            font=("Segoe UI", 9, "bold"),
            fg="#89b4fa", bg="#12121f",
            bd=1, relief="groove",
            padx=10, pady=8
        )
        f.pack(fill=tk.X, padx=10, pady=(6, 2))
        return f

    def _label(self, parent, text, fg="#a6adc8", font_size=9):
        tk.Label(parent, text=text, fg=fg, bg="#12121f",
                 font=("Segoe UI", font_size), justify=tk.LEFT, anchor="w").pack(fill=tk.X, pady=1)

    def _build_sidebar(self, sidebar):
        # === Mode Selection ===
        sec_mode = self._section(sidebar, "🎯  Prediction Mode")

        self.mode_var = tk.StringVar(value="compare")
        modes = [
            ("compare",  "Compare 2025 & 2026 Scenes (Test Mode)"),
            ("future",   "Forecast Future Year (beyond dataset)"),
        ]
        for val, lbl in modes:
            rb = tk.Radiobutton(
                sec_mode, text=lbl, variable=self.mode_var, value=val,
                command=self._on_mode_change,
                bg="#12121f", fg="#cdd6f4", selectcolor="#1e1e2e",
                activebackground="#12121f", activeforeground="#a6e3a1",
                font=("Segoe UI", 9)
            )
            rb.pack(anchor="w", pady=1)

        # === Compare Mode Inputs ===
        self.frame_compare = self._section(sidebar, "📅  Select Test Scene")

        self._label(self.frame_compare, "Pick a 2025 or 2026 scene to validate the model:")
        self.cbo_scenes = ttk.Combobox(self.frame_compare, state="readonly", font=("Segoe UI", 9))
        self.cbo_scenes.pack(fill=tk.X, pady=(3, 2))

        self.lbl_seq_info = tk.Label(
            self.frame_compare,
            text="→ The model uses the 4 consecutive satellite passes\n"
                 "   immediately before the selected target date.",
            fg="#6c7086", bg="#12121f", font=("Segoe UI", 8), justify=tk.LEFT
        )
        self.lbl_seq_info.pack(anchor="w", pady=(2, 0))

        # === Future Mode Inputs ===
        self.frame_future = self._section(sidebar, "🔭  Future Forecast Configuration")
        self.frame_future.pack_forget()

        self._label(self.frame_future,
                    "Enter a future year beyond the dataset.\n"
                    "The model will use the 4 most recent scenes\nas its temporal context.")

        yr_row = tk.Frame(self.frame_future, bg="#12121f")
        yr_row.pack(fill=tk.X, pady=(6, 2))
        tk.Label(yr_row, text="Year:", fg="#cdd6f4", bg="#12121f", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        self.entry_year = tk.Entry(yr_row, font=("Segoe UI", 11, "bold"),
                                   bg="#1e1e2e", fg="#a6e3a1", insertbackground="#a6e3a1",
                                   width=8, bd=0, relief=tk.FLAT)
        self.entry_year.insert(0, "2027")
        self.entry_year.pack(side=tk.LEFT)

        self._label(self.frame_future,
                    "⚠  No ground truth available for future years.\n"
                    "   Only the predicted map will be shown.",
                    fg="#f9e2af")

        # === Predict Button ===
        tk.Frame(sidebar, bg="#12121f", height=4).pack(fill=tk.X)
        self.btn_run = tk.Button(
            sidebar, text="▶  Run Prediction",
            command=self._run,
            bg="#a6e3a1", fg="#11111b",
            font=("Segoe UI", 12, "bold"),
            relief=tk.FLAT, pady=10, cursor="hand2"
        )
        self.btn_run.pack(fill=tk.X, padx=10, pady=(6, 3))

        # === Save Buttons ===
        save_row = tk.Frame(sidebar, bg="#12121f")
        save_row.pack(fill=tk.X, padx=10, pady=(0, 4))

        self.btn_save_tif = tk.Button(
            save_row, text="💾 GeoTIFF",
            command=self._save_tif,
            bg="#89dceb", fg="#11111b",
            font=("Segoe UI", 9, "bold"), relief=tk.FLAT, pady=5,
            state=tk.DISABLED, cursor="hand2"
        )
        self.btn_save_tif.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        self.btn_save_png = tk.Button(
            save_row, text="🖼 Export PNG",
            command=self._save_png,
            bg="#cba6f7", fg="#11111b",
            font=("Segoe UI", 9, "bold"), relief=tk.FLAT, pady=5,
            state=tk.DISABLED, cursor="hand2"
        )
        self.btn_save_png.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))

        # === Statistics Panel ===
        sec_stats = self._section(sidebar, "📊  Accuracy & Class Statistics")
        sec_stats.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 10))
        sec_stats.pack_propagate(True)

        self.txt_stats = tk.Text(
            sec_stats, bg="#0d0d1a", fg="#cdd6f4",
            font=("Consolas", 9), bd=0, padx=8, pady=6,
            state=tk.DISABLED
        )
        sb = ttk.Scrollbar(sec_stats, command=self.txt_stats.yview)
        self.txt_stats.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_stats.pack(fill=tk.BOTH, expand=True)

    def _build_plot(self):
        # 3 subplots: input sequence | ground truth | predicted | accuracy map
        # but show 4 panels total:
        # Row 1: [Input Sequence (last of 4)] | [Ground Truth] | [Prediction]
        # Row 2: [Accuracy Map / class bar]
        self.fig = plt.figure(facecolor="#0f0f17", figsize=(14, 7))
        self.fig.subplots_adjust(left=0.03, right=0.98, top=0.90, bottom=0.18, wspace=0.08, hspace=0.5)

        # 2 rows: top has 3 panels, bottom is shared legend + accuracy bar
        gs = self.fig.add_gridspec(2, 3, height_ratios=[5, 1.3])

        self.ax_input  = self.fig.add_subplot(gs[0, 0])
        self.ax_true   = self.fig.add_subplot(gs[0, 1])
        self.ax_pred   = self.fig.add_subplot(gs[0, 2])
        self.ax_legend = self.fig.add_subplot(gs[1, :])  # spans all columns

        for ax in [self.ax_input, self.ax_true, self.ax_pred, self.ax_legend]:
            ax.set_facecolor("#0f0f17")
            ax.axis("off")

        self._draw_placeholder()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_area)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        toolbar_frame = tk.Frame(self.plot_area, bg="#12121f")
        toolbar_frame.pack(fill=tk.X)
        toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        toolbar.config(background="#12121f")
        for w in toolbar.winfo_children():
            try: w.config(background="#12121f", fg="#cdd6f4")
            except: pass
        toolbar.update()

    def _draw_placeholder(self):
        for ax in [self.ax_input, self.ax_true, self.ax_pred]:
            ax.set_facecolor("#0d0d1a")
            ax.axis("off")
            ax.text(0.5, 0.5, "Press  ▶ Run Prediction\nto load results",
                    ha="center", va="center", color="#45475a",
                    fontsize=11, transform=ax.transAxes)
        self.ax_legend.axis("off")

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _initialize(self):
        try:
            # Load model
            if not os.path.exists(self.MODEL_PATH):
                self._status(f"❌  Model file not found: {self.MODEL_PATH}", "#f38ba8")
                return

            self.model = SpatiotemporalUNet(in_channels=1, num_classes=6).to(self.device)
            sd = torch.load(self.MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(sd)
            self.model.eval()

            # Discover dataset directory
            candidates = [self.DATA_DIR, "./PoC Export", ".", "./dataset"]
            found_dir = None
            for d in candidates:
                if os.path.isdir(d) and len(glob.glob(os.path.join(d, "*.tif"))) > 0:
                    found_dir = d
                    break

            if not found_dir:
                self._status("❌  No TIFF dataset folder found.", "#f38ba8")
                return

            self.DATA_DIR = found_dir
            raw = glob.glob(os.path.join(found_dir, "*.tif"))
            self.all_files = sorted(raw, key=lambda f: os.path.basename(f)[:8])

            # Test files = 2025 and 2026 (not seen during training)
            self.test_files = [
                f for f in self.all_files
                if len(os.path.basename(f)) >= 4
                and os.path.basename(f)[:4].isdigit()
                and int(os.path.basename(f)[:4]) > 2024
            ]

            # Populate combobox
            options = []
            for i in range(self.SEQ_LEN, len(self.test_files)):
                tgt = self.test_files[i]
                n = os.path.basename(tgt)
                d = n[:8]
                label = f"{d[:4]}-{d[4:6]}-{d[6:8]}  ({n[:34]})"
                options.append(label)
            self.cbo_scenes['values'] = options
            if options:
                self.cbo_scenes.current(0)

            n_total = len(self.all_files)
            n_train = len(self.all_files) - len(self.test_files)
            n_test  = len(self.test_files)
            self._status(
                f"✅  Model loaded | Dataset: {n_total} files  "
                f"({n_train} train 2015-2024 | {n_test} test 2025-2026)",
                "#a6e3a1"
            )
        except Exception as e:
            self._status(f"❌  Init error: {e}", "#f38ba8")
            messagebox.showerror("Error", str(e))

    # ------------------------------------------------------------------
    # Mode toggle
    # ------------------------------------------------------------------
    def _on_mode_change(self):
        m = self.mode_var.get()
        if m == "compare":
            self.frame_compare.pack(fill=tk.X, padx=10, pady=(6, 2))
            self.frame_future.pack_forget()
        else:
            self.frame_future.pack(fill=tk.X, padx=10, pady=(6, 2))
            self.frame_compare.pack_forget()

    # ------------------------------------------------------------------
    # Core prediction logic
    # ------------------------------------------------------------------
    def _run(self):
        if self.model is None:
            messagebox.showwarning("Not Ready", "Model not loaded.")
            return

        mode = self.mode_var.get()
        seq_paths = []
        tgt_path = None
        tgt_label = ""

        try:
            if mode == "compare":
                idx = self.cbo_scenes.current()
                if idx < 0:
                    messagebox.showwarning("Select Scene", "Please select a scene from the list.")
                    return
                tgt_idx = idx + self.SEQ_LEN
                seq_paths = self.test_files[idx : tgt_idx]
                tgt_path  = self.test_files[tgt_idx]
                d = os.path.basename(tgt_path)[:8]
                tgt_label = f"Target: {d[:4]}-{d[4:6]}-{d[6:8]}"

            else:  # future
                yr_str = self.entry_year.get().strip()
                if not yr_str.isdigit():
                    messagebox.showwarning("Input Error", "Please enter a valid 4-digit year.")
                    return
                yr = int(yr_str)
                if yr <= 2026:
                    if not messagebox.askyesno(
                        "Confirm",
                        f"Year {yr} exists in the dataset. Use 'Compare Mode' instead to get Ground Truth comparison.\n\nContinue with Future Forecast mode anyway?"
                    ):
                        return
                # Use latest 4 files in the whole dataset as context
                seq_paths = self.all_files[-self.SEQ_LEN:]
                tgt_path  = None
                latest = os.path.basename(seq_paths[-1])[:8]
                tgt_label = f"Future Forecast | Context ends: {latest}"

            # Read inputs
            seq_imgs = []
            for p in seq_paths:
                with rasterio.open(p) as src:
                    d = src.read()
                    if d.ndim == 2:
                        d = d[np.newaxis, :, :]
                    elif d.shape[0] > 1:
                        d = d[0:1, :, :]
                    seq_imgs.append(d)
                    self.last_meta = src.meta.copy()

            inp = torch.tensor(np.array(seq_imgs), dtype=torch.float32).unsqueeze(0).to(self.device)

            # Read ground truth
            self.actual_mask = None
            if tgt_path and os.path.exists(tgt_path):
                with rasterio.open(tgt_path) as src:
                    td = src.read()
                    self.actual_mask = td[0] if td.ndim == 3 else td

            # Run model
            self._status("⚙  Running model inference...", "#f9e2af")
            self.root.update()

            with torch.no_grad():
                out = self.model(inp)
                self.predicted_mask = torch.argmax(out, 1).squeeze(0).cpu().numpy()

            # Update displays
            self._update_plots(tgt_label, seq_paths)
            self._update_stats()

            self.btn_save_tif.config(state=tk.NORMAL)
            self.btn_save_png.config(state=tk.NORMAL)
            self._status(f"✅  Prediction complete — {tgt_label}", "#a6e3a1")

        except Exception as e:
            self._status(f"❌  Error: {e}", "#f38ba8")
            messagebox.showerror("Prediction Error", str(e))

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    def _update_plots(self, tgt_label, seq_paths):
        for ax in [self.ax_input, self.ax_true, self.ax_pred, self.ax_legend]:
            ax.clear()
            ax.axis("off")
            ax.set_facecolor("#0f0f17")

        norm = mcolors.BoundaryNorm(boundaries=np.arange(-0.5, 6, 1), ncolors=6)

        # --- Panel 1: Last input scene (reference) ---
        last_input_path = seq_paths[-1]
        with rasterio.open(last_input_path) as src:
            last_input = src.read(1)
        d = os.path.basename(last_input_path)[:8]
        d_fmt = f"{d[:4]}-{d[4:6]}-{d[6:8]}"

        self.ax_input.imshow(last_input, cmap=CMAP_LC, norm=norm, interpolation="nearest")
        self.ax_input.set_title(
            f"Last Input Scene\n{d_fmt}",
            color="#89b4fa", fontsize=11, fontweight="bold", pad=5
        )
        self.ax_input.text(
            0.02, 0.98,
            f"Sequence of {self.SEQ_LEN} consecutive scenes fed to model",
            transform=self.ax_input.transAxes, ha="left", va="top",
            color="#6c7086", fontsize=7
        )

        # --- Panel 2: Ground Truth or "Forecast" ---
        if self.actual_mask is not None:
            self.ax_true.imshow(self.actual_mask, cmap=CMAP_LC, norm=norm, interpolation="nearest")
            self.ax_true.set_title(
                f"Ground Truth\n{tgt_label.replace('Target: ', '')}",
                color="#f9e2af", fontsize=11, fontweight="bold", pad=5
            )
        else:
            self.ax_true.set_facecolor("#0d0d1a")
            self.ax_true.text(
                0.5, 0.5,
                "No Ground Truth\navailable for\nfuture years",
                ha="center", va="center", color="#45475a",
                fontsize=12, transform=self.ax_true.transAxes
            )
            self.ax_true.set_title(
                "Ground Truth\n(Not Available)",
                color="#6c7086", fontsize=11, fontweight="bold", pad=5
            )

        # --- Panel 3: Predicted Mask ---
        self.ax_pred.imshow(self.predicted_mask, cmap=CMAP_LC, norm=norm, interpolation="nearest")
        pred_title = "Predicted Land Cover" if self.actual_mask is not None else "Future Predicted Land Cover"
        self.ax_pred.set_title(
            f"{pred_title}\n{tgt_label.split('|')[-1].strip() if '|' in tgt_label else tgt_label}",
            color="#a6e3a1", fontsize=11, fontweight="bold", pad=5
        )

        # Accuracy overlay if ground truth available
        if self.actual_mask is not None:
            match = (self.predicted_mask == self.actual_mask).astype(np.uint8)
            acc = match.mean() * 100
            # Draw hatching on wrong pixels (overlay semi-transparent diff map on pred axis)
            diff_rgba = np.zeros((*match.shape, 4))
            diff_rgba[match == 0] = [0.95, 0.27, 0.33, 0.45]  # red wrong
            self.ax_pred.imshow(diff_rgba, interpolation="nearest")
            self.ax_pred.text(
                0.02, 0.02,
                f"Accuracy: {acc:.2f}%",
                transform=self.ax_pred.transAxes, ha="left", va="bottom",
                color="white", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#181825", alpha=0.8)
            )

        # --- Bottom: Class Legend ---
        self.ax_legend.axis("off")
        patches = [
            mpatches.Patch(facecolor=CLASS_COLORS[i], edgecolor="#45475a", linewidth=0.8,
                           label=f"  {CLASS_NAMES[i]}")
            for i in range(6)
        ]
        self.ax_legend.legend(
            handles=patches,
            loc="center",
            ncol=6,
            frameon=True,
            facecolor="#12121f",
            edgecolor="#313244",
            labelcolor="#cdd6f4",
            fontsize=9.5,
            handlelength=1.5,
            handleheight=1.2,
            columnspacing=1.0
        )
        self.ax_legend.set_title(
            "Land Cover Classes",
            color="#89b4fa", fontsize=10, fontweight="bold", loc="center", pad=2
        )

        self.fig.suptitle(
            "Spatiotemporal Land Cover Prediction  |  ConvLSTM-UNet Architecture",
            color="#cdd6f4", fontsize=12, fontweight="bold", y=0.97
        )

        self.canvas.draw()

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def _update_stats(self):
        pred = self.predicted_mask
        actual = self.actual_mask
        total = pred.size

        self.txt_stats.config(state=tk.NORMAL)
        self.txt_stats.delete("1.0", tk.END)

        lines = []

        if actual is not None:
            correct = np.sum(pred == actual)
            acc = correct / total * 100

            ious = []
            for c in range(6):
                p_c = pred == c
                t_c = actual == c
                inter = (p_c & t_c).sum()
                union = (p_c | t_c).sum()
                ious.append(inter / union if union > 0 else np.nan)
            miou = np.nanmean(ious)

            lines.append("┌─────────────────────────────┐")
            lines.append(f"│  Overall Accuracy:  {acc:6.2f}%  │")
            lines.append(f"│  Mean IoU (mIoU):   {miou:6.4f}  │")
            lines.append("└─────────────────────────────┘")
            lines.append("")

        lines.append("Per-Class Statistics (Predicted):")
        lines.append("─" * 36)
        lines.append(f"{'Cls':<4} {'Name':<15} {'%':>6} {'Pixels':>9}")
        lines.append("─" * 36)
        for c in range(6):
            cnt = np.sum(pred == c)
            pct = cnt / total * 100
            name = CLASS_NAMES[c].split("/")[0].strip()[:14]
            iou_str = ""
            if actual is not None:
                p_c = pred == c
                t_c = actual == c
                inter = (p_c & t_c).sum()
                union = (p_c | t_c).sum()
                iou_val = inter / union if union > 0 else float('nan')
                iou_str = f"  IoU={iou_val:.3f}"
            lines.append(f"  {c}  {name:<15} {pct:5.2f}%  {cnt:>8,}{iou_str}")

        self.txt_stats.insert(tk.END, "\n".join(lines))
        self.txt_stats.config(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # Save / Export
    # ------------------------------------------------------------------
    def _save_tif(self):
        if self.predicted_mask is None or self.last_meta is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save Predicted GeoTIFF",
            defaultextension=".tif",
            filetypes=[("GeoTIFF", "*.tif")],
            initialfile="predicted_land_cover.tif"
        )
        if not path:
            return
        try:
            meta = self.last_meta.copy()
            meta.update(driver="GTiff", dtype=rasterio.uint8, count=1,
                        height=self.predicted_mask.shape[0],
                        width=self.predicted_mask.shape[1])
            with rasterio.open(path, "w", **meta) as dst:
                dst.write(self.predicted_mask.astype(np.uint8), 1)
            messagebox.showinfo("Saved", f"GeoTIFF saved:\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _save_png(self):
        if self.predicted_mask is None:
            return
        path = filedialog.asksaveasfilename(
            title="Export Plot as Image",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("JPEG", "*.jpg")],
            initialfile="land_cover_comparison.png"
        )
        if not path:
            return
        try:
            self.fig.savefig(path, dpi=300, bbox_inches="tight",
                             facecolor=self.fig.get_facecolor())
            messagebox.showinfo("Exported", f"Plot exported:\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _status(self, msg, color="#f9e2af"):
        self.lbl_status.config(text=msg, fg=color)
        self.root.update_idletasks()


# =====================================================================
# Run
# =====================================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = LandCoverApp(root)
    root.mainloop()
