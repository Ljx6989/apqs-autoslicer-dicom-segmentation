# -*- coding: utf-8 -*-
import os
import sys
import time
import threading
import subprocess
import json
from pathlib import Path
import shutil

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import re

HERE = Path(__file__).resolve().parent
LOG_FILE = HERE / "gui_run.log"
SETTINGS_FILE = HERE / "gui_settings.json"

# ====== 默认内置路径（按你的截图）======
DEFAULT_DICOM_ROOT = ""
DEFAULT_OUTPUT_ROOT = ""
DEFAULT_SLICER_EXE = ""
DEFAULT_DCM2NIIX_EXE = "dcm2niix"

DEFAULT_NN_RAW = ""
DEFAULT_NN_PRE = ""
DEFAULT_NN_RESULTS = ""
DEFAULT_NNUNET_PREDICT_EXE = "nnUNetv2_predict"

DEFAULT_CT_DATASET_JSON = ""
DEFAULT_MR_DATASET_JSON = ""

# GUI 里的 fold 路径
DEFAULT_CT_FOLD = ""
DEFAULT_MR_FOLD = ""

DEFAULT_DEVICE = "cuda"
DEFAULT_KEEP_DICOM = "0"
DEFAULT_KEEP_NNUNET = "0"
DEFAULT_KEEP_ONLY_NRRD = "1"
DEFAULT_MODALITY_FILTER = "all"


def filelog(msg: str):
    try:
        with open(LOG_FILE, "a", encoding="utf-8", errors="replace") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    except Exception:
        pass


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("AP-QS AutoSlicer - DICOM -> nnU-Net -> 3D Slicer")

        # 清空旧日志
        try:
            with open(LOG_FILE, "w", encoding="utf-8", errors="replace") as f:
                f.write("")
        except Exception:
            pass
        filelog("GUI started")

        self._build_vars()
        self._load_settings()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # 启动时写入一条可见日志
        self.log("[GUI] Ready. Click 'Run batch' to start.\n")

    def _build_vars(self):
        self.dicom_root = tk.StringVar(value=DEFAULT_DICOM_ROOT)
        self.output_root = tk.StringVar(value=DEFAULT_OUTPUT_ROOT)
        self.slicer_exe = tk.StringVar(value=DEFAULT_SLICER_EXE)
        self.dcm2niix_exe = tk.StringVar(value=DEFAULT_DCM2NIIX_EXE)

        self.nn_raw = tk.StringVar(value=DEFAULT_NN_RAW)
        self.nn_pre = tk.StringVar(value=DEFAULT_NN_PRE)
        self.nn_results = tk.StringVar(value=DEFAULT_NN_RESULTS)
        self.nnunet_predict = tk.StringVar(value=DEFAULT_NNUNET_PREDICT_EXE)

        self.ct_fold = tk.StringVar(value=DEFAULT_CT_FOLD)
        self.mr_fold = tk.StringVar(value=DEFAULT_MR_FOLD)
        self.device = tk.StringVar(value=DEFAULT_DEVICE)

        self.ct_dsjson = tk.StringVar(value=DEFAULT_CT_DATASET_JSON)
        self.mr_dsjson = tk.StringVar(value=DEFAULT_MR_DATASET_JSON)

        self.keep_dicom = tk.StringVar(value=DEFAULT_KEEP_DICOM)
        self.keep_nnunet = tk.StringVar(value=DEFAULT_KEEP_NNUNET)
        self.keep_only_nrrd = tk.StringVar(value=DEFAULT_KEEP_ONLY_NRRD)
        self.modality_filter = tk.StringVar(value=DEFAULT_MODALITY_FILTER)
        self.patient_range = tk.StringVar(value="")
        self._pause_flag_path = ""
        self._progress_total = 0
        self._progress_done = 0
        self._success_count = 0
        self._fail_count = 0
        self._progress_detail = ""

    def _settings_fields(self):
        return {
            "dicom_root": self.dicom_root,
            "output_root": self.output_root,
            "patient_range": self.patient_range,
            "slicer_exe": self.slicer_exe,
            "dcm2niix_exe": self.dcm2niix_exe,
            "nn_raw": self.nn_raw,
            "nn_pre": self.nn_pre,
            "nn_results": self.nn_results,
            "nnunet_predict": self.nnunet_predict,
            "ct_fold": self.ct_fold,
            "mr_fold": self.mr_fold,
            "device": self.device,
            "ct_dsjson": self.ct_dsjson,
            "mr_dsjson": self.mr_dsjson,
            "keep_dicom": self.keep_dicom,
            "keep_nnunet": self.keep_nnunet,
            "keep_only_nrrd": self.keep_only_nrrd,
            "modality_filter": self.modality_filter,
        }

    def _load_settings(self):
        try:
            if not SETTINGS_FILE.exists():
                return
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            for key, var in self._settings_fields().items():
                if key in data and isinstance(data[key], str):
                    var.set(data[key])
            if self.modality_filter.get().strip() not in {"all", "CT", "MR"}:
                self.modality_filter.set(DEFAULT_MODALITY_FILTER)
        except Exception:
            pass

    def _save_settings(self):
        try:
            data = {k: v.get() for k, v in self._settings_fields().items()}
            SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _row(self, r, label, var, browse_fn=None, width=90):
        tk.Label(self.main, text=label, anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=4)
        ent = tk.Entry(self.main, textvariable=var, width=width)
        ent.grid(row=r, column=1, sticky="we", padx=8, pady=4)
        if browse_fn:
            tk.Button(self.main, text="Browse", command=browse_fn).grid(row=r, column=2, padx=8, pady=4)
        return ent

    def _build_ui(self):
        # Scrollable main frame to avoid controls going off-screen
        canvas = tk.Canvas(self.root, borderwidth=0)
        vscroll = tk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self.main = tk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=self.main, anchor="nw")

        def _on_frame_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_configure(event):
            canvas.itemconfig(window_id, width=event.width)

        self.main.bind("<Configure>", _on_frame_configure)
        canvas.bind("<Configure>", _on_canvas_configure)

        # Mouse wheel support (Windows/macOS) + Linux
        def _on_mouse_wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_mouse_wheel_linux(event):
            canvas.yview_scroll(-1 if event.num == 4 else 1, "units")

        self.main.bind_all("<MouseWheel>", _on_mouse_wheel)
        self.main.bind_all("<Button-4>", _on_mouse_wheel_linux)
        self.main.bind_all("<Button-5>", _on_mouse_wheel_linux)
        self.main.grid_columnconfigure(1, weight=1)

        r = 0
        self._row(r, "DICOM Root (each patient = one folder)", self.dicom_root,
                  lambda: self.pick_dir(self.dicom_root)); r += 1
        self._row(r, "Output Root", self.output_root,
                  lambda: self.pick_dir(self.output_root)); r += 1
        self._row(r, "Patient range (e.g. 200-400, empty=all)", self.patient_range, None, width=20); r += 1
        self._row(r, "3D Slicer exe", self.slicer_exe,
                  lambda: self.pick_file(self.slicer_exe, [("Slicer.exe", "Slicer.exe"), ("All", "*.*")])); r += 1
        self._row(r, "dcm2niix.exe", self.dcm2niix_exe,
                  lambda: self.pick_file(self.dcm2niix_exe, [("dcm2niix.exe", "dcm2niix.exe"), ("All", "*.*")])); r += 1

        tk.Label(self.main, text="— nnU-Net paths —", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=(10, 2)); r += 1
        self._row(r, "nnUNet_raw", self.nn_raw, lambda: self.pick_dir(self.nn_raw)); r += 1
        self._row(r, "nnUNet_preprocessed", self.nn_pre, lambda: self.pick_dir(self.nn_pre)); r += 1
        self._row(r, "nnUNet_results (contains DatasetXXX...)", self.nn_results, lambda: self.pick_dir(self.nn_results)); r += 1
        self._row(r, "nnUNetv2_predict (exe/script)", self.nnunet_predict, lambda: self.pick_file(self.nnunet_predict, [("nnUNetv2_predict", "*.*"), ("All", "*.*")])); r += 1

        tk.Label(self.main, text="— Choose model folds (nnU-Net v2 fold_0 folder) —", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=(10, 2)); r += 1
        self._row(r, "CT model fold path (fold_0)", self.ct_fold, lambda: self.pick_dir(self.ct_fold)); r += 1
        self._row(r, "MRI model fold path (fold_0)", self.mr_fold, lambda: self.pick_dir(self.mr_fold)); r += 1

        self._row(r, "DEVICE (cuda/cpu)", self.device, None, width=20); r += 1

        tk.Label(self.main, text="— dataset.json (for organ names) —", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=(10, 2)); r += 1
        self._row(r, "CT dataset.json", self.ct_dsjson, lambda: self.pick_file(self.ct_dsjson, [("dataset.json", "*.json"), ("All", "*.*")])); r += 1
        self._row(r, "MRI dataset.json", self.mr_dsjson, lambda: self.pick_file(self.mr_dsjson, [("dataset.json", "*.json"), ("All", "*.*")])); r += 1

        tk.Label(self.main, text="— Cleanup options —", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=(10, 2)); r += 1
        self._row(r, "KEEP_TMP_DICOM (0/1)", self.keep_dicom, None, width=10); r += 1
        self._row(r, "KEEP_TMP_NNUNET (0/1)", self.keep_nnunet, None, width=10); r += 1
        self._row(r, "KEEP_ONLY_NRRD (0/1)  (keep only image.nrrd + mask.seg.nrrd + run_meta.json + stats CSV)", self.keep_only_nrrd, None, width=10); r += 1

        tk.Label(self.main, text="Modality filter", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=4)
        ttk.Combobox(
            self.main,
            textvariable=self.modality_filter,
            values=("all", "CT", "MR"),
            state="readonly",
            width=17,
        ).grid(row=r, column=1, sticky="w", padx=8, pady=4)
        tk.Label(self.main, text="all=按 DICOM 自动处理 CT+MR；CT/MR=只处理对应模态", anchor="w").grid(
            row=r, column=2, sticky="w", padx=8, pady=4
        )
        r += 1

        # Progress + result summary
        tk.Label(self.main, text="Progress:", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=(10, 2)); r += 1
        self.progress_label = tk.Label(self.main, text="Progress: 0/0", anchor="w")
        self.progress_label.grid(row=r, column=0, sticky="w", padx=8, pady=2)
        self.progress_bar = ttk.Progressbar(self.main, orient="horizontal", length=300, mode="determinate")
        self.progress_bar.grid(row=r, column=1, sticky="we", padx=8, pady=2)
        self.result_label = tk.Label(self.main, text="Success: 0 | Fail: 0", anchor="e")
        self.result_label.grid(row=r, column=2, sticky="e", padx=8, pady=2)
        r += 1

        tk.Label(self.main, text="Result Summary:", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=(10, 2)); r += 1
        self.result_text = tk.Text(self.main, height=8, width=120, state="disabled")
        self.result_text.grid(row=r, column=0, columnspan=3, sticky="nsew", padx=8, pady=4)
        r += 1

        # Log box
        tk.Label(self.main, text="Log:", anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=(10, 2)); r += 1
        self.log_text = tk.Text(self.main, height=18, width=120, state="disabled")
        self.log_text.grid(row=r, column=0, columnspan=3, sticky="nsew", padx=8, pady=4)
        self.main.grid_rowconfigure(r, weight=1)
        r += 1

        # Buttons
        btn_frame = tk.Frame(self.main)
        btn_frame.grid(row=r, column=0, columnspan=3, sticky="e", padx=8, pady=8)

        self.run_btn = tk.Button(btn_frame, text="Run batch", command=self.on_run)
        self.pause_btn = tk.Button(btn_frame, text="Pause", command=self.on_pause_toggle, state="disabled")
        self.pause_btn.pack(side="right", padx=6)
        self.run_btn.pack(side="right", padx=6)

        tk.Button(btn_frame, text="Quit", command=self.on_close).pack(side="right", padx=6)

    def log(self, msg: str):
        if not msg.endswith("\n"):
            msg += "\n"
        # GUI
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        self.root.update_idletasks()
        # File
        filelog(msg.rstrip("\n"))

    def _append_result(self, msg: str):
        if not msg.endswith("\n"):
            msg += "\n"
        self.result_text.configure(state="normal")
        self.result_text.insert("end", msg)
        self.result_text.see("end")
        self.result_text.configure(state="disabled")
        self.root.update_idletasks()

    def _append_grouped_result(self, patient: str, msg: str):
        if not hasattr(self, '_result_patients_shown'):
            self._result_patients_shown = set()
        if patient and patient not in self._result_patients_shown:
            self.result_text.configure(state="normal")
            self.result_text.insert("end", f"Patient: {patient}\n")
            self.result_text.configure(state="disabled")
            self._result_patients_shown.add(patient)
        if patient:
            self._append_result(f"  {msg}")
        else:
            self._append_result(msg)

    def _update_progress_ui(self):
        if self._progress_detail:
            self.progress_label.configure(
                text=f"Progress: {self._progress_done}/{self._progress_total}  {self._progress_detail}"
            )
        else:
            self.progress_label.configure(text=f"Progress: {self._progress_done}/{self._progress_total}")
        self.result_label.configure(text=f"Success: {self._success_count} | Fail: {self._fail_count}")
        if self._progress_total > 0:
            self.progress_bar.configure(maximum=self._progress_total, value=self._progress_done)
        else:
            self.progress_bar.configure(maximum=1, value=0)

    def _handle_output_line(self, line: str):
        self.log(line.rstrip("\n"))

        if line.startswith("[PROGRESS]"):
            m = re.match(r"\[PROGRESS\]\s*(\d+)\s*/\s*(\d+)\s*(.*)", line)
            if m:
                self._progress_done = int(m.group(1))
                self._progress_total = int(m.group(2))
                self._progress_detail = m.group(3).strip()
                self._update_progress_ui()
            return

        if line.startswith("[SUCCESS]") or line.startswith("[FAIL]"):
            status = "SUCCESS" if line.startswith("[SUCCESS]") else "FAIL"
            kv = {}
            for m in re.finditer(r"(patient|series|modality|out|error)=([^ ]+.*?)(?=\s+(?:patient|series|modality|out|error)=|$)", line):
                kv[m.group(1)] = m.group(2).strip()
            patient = kv.get("patient", "")
            series = kv.get("series", "")
            modality = kv.get("modality", "")
            tail = kv.get("out") or kv.get("error") or ""
            if patient and series:
                if status == "SUCCESS":
                    display = f"[SUCCESS] {modality} {series} -> {tail}".strip()
                else:
                    display = f"[FAIL] {modality} {series} :: {tail}".strip()
                self._append_grouped_result(patient, display)
            else:
                self._append_result(line.strip())
            if status == "SUCCESS":
                self._success_count += 1
            else:
                self._fail_count += 1
            self._update_progress_ui()
            return

    def on_pause_toggle(self):
        if not self._pause_flag_path:
            return
        try:
            flag = Path(self._pause_flag_path)
            if flag.exists():
                flag.unlink()
                self.pause_btn.configure(text="Pause")
                self.log("[GUI] Resume requested")
            else:
                flag.parent.mkdir(parents=True, exist_ok=True)
                flag.write_text("pause", encoding="utf-8")
                self.pause_btn.configure(text="Resume")
                self.log("[GUI] Pause requested")
        except Exception as e:
            self.log(f"[GUI] Pause toggle failed: {e}")

    def pick_dir(self, var: tk.StringVar):
        d = filedialog.askdirectory()
        if d:
            var.set(d)

    def pick_file(self, var: tk.StringVar, filetypes):
        p = filedialog.askopenfilename(filetypes=filetypes)
        if p:
            var.set(p)

    def on_run(self):
        # 立刻有反馈
        self.log("[GUI] Clicked Run")
        self._save_settings()
        self.run_btn.configure(state="disabled")
        self._progress_total = 0
        self._progress_done = 0
        self._success_count = 0
        self._fail_count = 0
        self._progress_detail = ""
        self.progress_label.configure(text="Progress: 0/0")
        self.result_label.configure(text="Success: 0 | Fail: 0")
        self.progress_bar.configure(maximum=1, value=0)
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.configure(state="disabled")

        self._result_patients_shown = set()
        modality_filter = self.modality_filter.get().strip()
        if modality_filter not in {"all", "CT", "MR"}:
            modality_filter = DEFAULT_MODALITY_FILTER
            self.modality_filter.set(modality_filter)

        base = self.output_root.get().strip() or self.dicom_root.get().strip() or str(HERE)
        self._pause_flag_path = str(Path(base) / "_pause.flag")
        try:
            Path(self._pause_flag_path).parent.mkdir(parents=True, exist_ok=True)
            if Path(self._pause_flag_path).exists():
                Path(self._pause_flag_path).unlink()
        except Exception:
            pass
        # 基本校验
        if not self.dicom_root.get().strip():
            messagebox.showerror("Error", "DICOM Root is empty")
            self.run_btn.configure(state="normal")
            return
        if not Path(self.slicer_exe.get().strip()).exists():
            messagebox.showerror("Error", f"Slicer.exe not found:\n{self.slicer_exe.get().strip()}")
            self.run_btn.configure(state="normal")
            return
        if not Path(self.dcm2niix_exe.get().strip()).exists():
            messagebox.showerror("Error", f"dcm2niix.exe not found:\n{self.dcm2niix_exe.get().strip()}")
            self.run_btn.configure(state="normal")
            return
        nn_exe = self.nnunet_predict.get().strip()
        if nn_exe:
            if not Path(nn_exe).exists() and not shutil.which(nn_exe):
                messagebox.showerror("Error", f"nnUNetv2_predict not found:\n{nn_exe}")
                self.run_btn.configure(state="normal")
                return

        # fold 可以至少选一个（CT或MR）
        if not self.ct_fold.get().strip() and not self.mr_fold.get().strip():
            messagebox.showerror("Error", "Please choose at least one model fold path (CT or MRI).")
            self.run_btn.configure(state="normal")
            return
        if modality_filter == "CT" and not self.ct_fold.get().strip():
            messagebox.showerror("Error", "Modality filter is CT, but CT model fold path is empty.")
            self.run_btn.configure(state="normal")
            return
        if modality_filter == "MR" and not self.mr_fold.get().strip():
            messagebox.showerror("Error", "Modality filter is MR, but MRI model fold path is empty.")
            self.run_btn.configure(state="normal")
            return

        # 组命令：调用 run_batch_nnunet_slicer.py
        script = HERE / "run_batch_nnunet_slicer.py"
        if not script.exists():
            messagebox.showerror("Error", f"Missing script:\n{script}")
            self.run_btn.configure(state="normal")
            return

        cmd = [
            sys.executable, str(script),
            "--dicom-root", self.dicom_root.get().strip(),
            "--output-root", self.output_root.get().strip(),
            "--slicer", self.slicer_exe.get().strip(),
            "--dcm2niix", self.dcm2niix_exe.get().strip(),
            "--nn-raw", self.nn_raw.get().strip(),
            "--nn-preprocessed", self.nn_pre.get().strip(),
            "--nn-results", self.nn_results.get().strip(),
            "--nnunet-predict-exe", self.nnunet_predict.get().strip(),
            "--ct-fold", self.ct_fold.get().strip(),
            "--mr-fold", self.mr_fold.get().strip(),
            "--device", self.device.get().strip(),
            "--ct-dataset-json", self.ct_dsjson.get().strip(),
            "--mr-dataset-json", self.mr_dsjson.get().strip(),
            "--patient-range", self.patient_range.get().strip(),
            "--modality-filter", modality_filter,
            "--pause-flag", self._pause_flag_path,
            "--keep-tmp-dicom", self.keep_dicom.get().strip(),
            "--keep-tmp-nnunet", self.keep_nnunet.get().strip(),
            "--keep-only-nrrd", self.keep_only_nrrd.get().strip(),
        ]

        # 打印命令（可复制到命令行复现）
        self.log("[GUI] Launch command:")
        self.log(" ".join([f'"{x}"' if " " in x else x for x in cmd]))

        # 用线程跑子进程并实时回显
        self.pause_btn.configure(state="normal", text="Pause")

        def worker():
            try:
                env = os.environ.copy()
                env["nnUNet_raw"] = self.nn_raw.get().strip()
                env["nnUNet_preprocessed"] = self.nn_pre.get().strip()
                env["nnUNet_results"] = self.nn_results.get().strip()
                env["NNUNET_PREDICT_EXE"] = self.nnunet_predict.get().strip()

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(HERE),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                )
                for line in proc.stdout:
                    if line:
                        self._handle_output_line(line.rstrip("\n"))
                rc = proc.wait()
                self.log(f"[GUI] Process exited with code: {rc}")
            except Exception as e:
                self.log(f"[GUI] Failed: {e}")
                try:
                    messagebox.showerror("Run failed", str(e))
                except Exception:
                    pass
            finally:
                try:
                    if self._pause_flag_path and Path(self._pause_flag_path).exists():
                        Path(self._pause_flag_path).unlink()
                except Exception:
                    pass
                self.pause_btn.configure(state="disabled", text="Pause")
                self.run_btn.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()

    def on_close(self):
        self._save_settings()
        self.root.destroy()


def main():
    # 启动即写日志
    filelog("Entering main()")
    root = tk.Tk()
    app = App(root)
    filelog("Entering Tk mainloop()")
    root.mainloop()
    filelog("GUI closed")


if __name__ == "__main__":
    main()
