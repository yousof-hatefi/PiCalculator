"""رابط گرافیکی محاسبه‌ی π برای ویندوز ۱۰/۱۱ (tkinter)."""
import multiprocessing as mp
import os
import queue
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import psutil

import hardware
import pi_checkpoint
import pi_engine

APP_DIR = os.path.join(os.path.expanduser("~"), "PiDigits")
LEGACY_CKPT = os.path.join(APP_DIR, "progress.ckpt")   # فرمت قدیمی (فقط خواندنی/واردسازی)
PRESETS = [("۱ میلیون", 10**6), ("۱۰۰ میلیون", 10**8), ("۱ میلیارد", 10**9)]


def fmt_time(sec):
    if sec is None:
        return "—"
    sec = int(sec)
    return f"{sec//3600:02d}:{sec%3600//60:02d}:{sec%60:02d}"


class App:
    def __init__(self, root):
        self.root = root
        root.title("محاسبه‌گر π")
        root.geometry("760x640")
        os.makedirs(APP_DIR, exist_ok=True)
        self.hw = hardware.detect()
        self.proc = None
        self.cmd_q = self.evt_q = None
        self.state = "idle"        # idle | running | paused | stopping
        self.digits = 0
        self.active = 0.0
        self.target = None
        self.out_path = None
        self.workers = max(1, self.hw["cores_physical"])
        self._gpu_t = 0.0
        self.eta = None            # ثانیه‌ی باقی‌مانده طبق آخرین پیام موتور
        self.eta_t = 0.0           # لحظه‌ی دریافت آن پیام (برای شمارش معکوس فاز نهایی)
        self.frac = None
        self.closing = False
        self.closing_t = 0.0
        self._build()
        psutil.cpu_percent(None)
        self.root.after(200, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- ساخت رابط ----------
    def _build(self):
        pad = {"padx": 8, "pady": 4}
        hw = ttk.LabelFrame(self.root, text="سخت‌افزار شناسایی‌شده")
        hw.pack(fill="x", **pad)
        g = self.hw["gpu"]
        gpu_txt = (f"{g['name']} | VRAM: {g['vram_total_mb']} MB" if g else "GPU NVIDIA یافت نشد")
        info = (f"CPU: {self.hw['cpu']}\n"
                f"هسته‌ها: {self.hw['cores_physical']} فیزیکی / {self.hw['cores_logical']} منطقی"
                f" | فرکانس: {self.hw['mhz']} MHz\n"
                f"RAM: {self.hw['ram_total_gb']:.1f} GB | GPU: {gpu_txt}\n"
                f"سیستم‌عامل: {self.hw['os']} | معماری: {self.hw['arch']}\n"
                f"دستورالعمل‌ها: {', '.join(self.hw['cpu_flags']) or 'نامشخص'}")
        ttk.Label(hw, text=info, justify="left").pack(anchor="w", padx=6, pady=4)

        ctl = ttk.LabelFrame(self.root, text="هدف")
        ctl.pack(fill="x", **pad)
        ttk.Label(ctl, text="تعداد ارقام:").grid(row=0, column=0, padx=6, pady=6, sticky="e")
        self.digits_var = tk.StringVar(value="100000000")
        ttk.Entry(ctl, textvariable=self.digits_var, width=18).grid(row=0, column=1, sticky="w")
        for i, (label, val) in enumerate(PRESETS):
            ttk.Button(ctl, text=label,
                       command=lambda v=val: self.digits_var.set(str(v))).grid(row=0, column=2+i, padx=3)
        self.unlimited = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctl, text="حداکثر (تا STOP)", variable=self.unlimited).grid(
            row=0, column=5, padx=6)
        ttk.Label(ctl, text="تعداد worker:").grid(row=1, column=0, padx=6, pady=4, sticky="e")
        self.workers_var = tk.IntVar(value=self.workers)
        ttk.Spinbox(ctl, from_=1, to=max(1, self.hw["cores_logical"]), width=6,
                    textvariable=self.workers_var).grid(row=1, column=1, sticky="w")
        ttk.Label(ctl, text="سقف RAM (GB، ۰ = بدون سقف):").grid(row=1, column=2, columnspan=2,
                                                                   padx=6, sticky="e")
        self.mem_var = tk.StringVar(value="0")
        ttk.Entry(ctl, textvariable=self.mem_var, width=8).grid(row=1, column=4, sticky="w")

        btns = ttk.Frame(self.root)
        btns.pack(fill="x", **pad)
        self.btn_start = ttk.Button(btns, text="START", command=self._start)
        self.btn_pause = ttk.Button(btns, text="PAUSE", command=lambda: self._send(("pause",)))
        self.btn_resume = ttk.Button(btns, text="RESUME", command=lambda: self._send(("resume",)))
        self.btn_stop = ttk.Button(btns, text="STOP", command=lambda: self._send(("stop",)))
        self.btn_save = ttk.Button(btns, text="SAVE  (ذخیره‌ی نتیجه‌ی فعلی)", command=self._save)
        for b in (self.btn_start, self.btn_pause, self.btn_resume, self.btn_stop, self.btn_save):
            b.pack(side="left", padx=4, ipadx=6, ipady=4)

        self.bar = ttk.Progressbar(self.root, maximum=100)
        self.bar.pack(fill="x", **pad)

        st = ttk.LabelFrame(self.root, text="آمار زنده")
        st.pack(fill="x", **pad)
        self.stat_vars = {}
        rows = [("وضعیت", "status"), ("ارقام محاسبه‌شده", "digits"),
                ("سرعت (رقم/ثانیه)", "speed"), ("زمان محاسبه", "elapsed"),
                ("تخمین زمان باقی‌مانده", "eta"), ("CPU", "cpu"),
                ("RAM مصرفی برنامه", "ram"), ("GPU / VRAM", "gpu")]
        for i, (label, key) in enumerate(rows):
            r, c = divmod(i, 2)
            ttk.Label(st, text=label + ":").grid(row=r, column=c*2, sticky="e", padx=6, pady=2)
            var = tk.StringVar(value="—")
            self.stat_vars[key] = var
            ttk.Label(st, textvariable=var).grid(row=r, column=c*2+1, sticky="w", padx=6)

        logf = ttk.LabelFrame(self.root, text="گزارش")
        logf.pack(fill="both", expand=True, **pad)
        self.log = tk.Text(logf, height=8, wrap="word")
        self.log.pack(fill="both", expand=True, padx=4, pady=4)
        self._update_buttons()

    def _log(self, text):
        self.log.insert("end", time.strftime("%H:%M:%S ") + text + "\n")
        self.log.see("end")

    def _update_buttons(self):
        s = self.state
        self.btn_start.config(state="normal" if s == "idle" else "disabled")
        self.btn_pause.config(state="normal" if s == "running" else "disabled")
        self.btn_resume.config(state="normal" if s == "paused" else "disabled")
        self.btn_stop.config(state="normal" if s in ("running", "paused") else "disabled")
        self.btn_save.config(state="normal" if s != "stopping" else "disabled")

    # ---------- کنترل ----------
    def _alive(self):
        return self.proc is not None and self.proc.is_alive()

    def _start(self):
        try:
            if self.unlimited.get():
                target = None
            else:
                target = int(self.digits_var.get().replace(",", "").strip())
                if target < 1:
                    raise ValueError
        except ValueError:
            messagebox.showerror("خطا", "تعداد ارقام باید عدد صحیح مثبت باشد.")
            return
        try:
            self.workers = max(1, int(self.workers_var.get()))
            self.mem_gb = float(self.mem_var.get().replace(",", ".") or 0)
            if self.mem_gb < 0:
                raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showerror("خطا", "تعداد worker و سقف RAM باید عدد معتبر باشند.")
            return
        default = f"pi_{target if target else 'max'}.txt"
        path = filedialog.asksaveasfilename(title="ذخیره‌ی خروجی در", defaultextension=".txt",
                                            initialfile=default,
                                            filetypes=[("Text", "*.txt")])
        if not path:
            return
        self.target, self.out_path = target, path
        self.digits, self.active = 0, 0.0
        self.eta = self.frac = None
        self._spawn(save_only=False)
        self.state = "running"
        self._update_buttons()
        self._log(f"شروع محاسبه: {'حداکثر' if target is None else f'{target:,} رقم'} | {self.workers} فرایند")

    def _spawn(self, save_only, out=None, target="__self__"):
        if target == "__self__":
            target = self.target
        self.cmd_q, self.evt_q = mp.Queue(), mp.Queue()
        meta = {"target_digits": target, "algorithm": "Chudnovsky + balanced binary splitting",
                "cpu": self.hw["cpu"], "workers": self.workers}
        mem = int(getattr(self, "mem_gb", 0) * 2**30) or None
        ckpt = pi_checkpoint.path_for(APP_DIR, target)
        self.proc = mp.Process(target=pi_engine.worker,
                               args=(target, ckpt, out or self.out_path, self.cmd_q,
                                     self.evt_q, self.workers, save_only, meta, mem, 
                                     pi_engine.BLOCK_TERMS, LEGACY_CKPT))
        self.proc.start()

    def _send(self, cmd):
        if self.cmd_q is None or not self._alive():
            return
        self.cmd_q.put(cmd)
        if cmd[0] == "pause":
            self._log("توقف موقت درخواست شد (حداکثر چند دهم ثانیه).")
        elif cmd[0] == "stop":
            self.state = "stopping"
            self._log("درخواست توقف ثبت شد؛ وضعیت ذخیره می‌شود.")
        elif cmd[0] == "resume":
            self.state = "running"
            self._log("ادامه‌ی محاسبه.")
        self._update_buttons()

    def _save(self):
        path = filedialog.asksaveasfilename(title="ذخیره‌ی نتیجه در", defaultextension=".txt",
                                            initialfile="pi_partial.txt",
                                            filetypes=[("Text", "*.txt")])
        if not path:
            return
        if self._alive():
            self.cmd_q.put(("save", path))
            return
        try:   # هدف را از کادر ورودی می‌گیریم، نه از وضعیت قبلی برنامه (کار بعد از ری‌استارت)
            target = None if self.unlimited.get() else int(
                self.digits_var.get().replace(",", "").strip())
        except ValueError:
            messagebox.showerror("خطا", "تعداد ارقام باید عدد صحیح مثبت باشد.")
            return
        base = pi_checkpoint.path_for(APP_DIR, target)
        if any(os.path.exists(x) for x in (base, base + ".prev", base + ".tmp", LEGACY_CKPT)):
            self._spawn(save_only=True, out=path, target=target)
        else:
            messagebox.showinfo("اطلاع", "برای این هدف هنوز نتیجه‌ای برای ذخیره وجود ندارد.")

    def _on_close(self):
        if self._alive():
            if not messagebox.askyesno("خروج", "محاسبه در حال اجراست. با خروج، پیشرفت ذخیره و "
                                               "در اجرای بعدی ادامه داده می‌شود. خارج شوم؟"):
                return
            # خروج بدون قفل شدن پنجره: STOP می‌فرستیم و در _poll منتظر پایان می‌مانیم.
            self.closing, self.closing_t = True, time.time()
            self.state = "stopping"
            self._update_buttons()
            self.cmd_q.put(("stop",))
            self._log("در حال ذخیره‌ی پیشرفت و خروج...")
            return
        self.root.destroy()

    # ---------- دریافت پیام‌ها و به‌روزرسانی آمار ----------
    def _poll(self):
        if self.evt_q is not None:
            while True:
                try:
                    msg = self.evt_q.get_nowait()
                except queue.Empty:
                    break
                self._handle(msg)
        if self.proc is not None and not self._alive() and self.state != "idle":
            code = self.proc.exitcode
            if code not in (0, None) and not self.closing:
                self._log(f"پردازش محاسبه به‌طور غیرمنتظره پایان یافت (کد {code}؛ ممکن است کمبود "
                          "حافظه باشد). آخرین checkpoint معتبر حفظ شده است.")
            self.state = "idle"
            self._update_buttons()
        if self.closing:
            if not self._alive():
                self.root.destroy()
                return
            if time.time() - self.closing_t > 600:     # آخرین راه: checkpoint قبلی سالم است
                self.proc.terminate()
        self._refresh_stats()
        self.root.after(200, self._poll)

    def _handle(self, msg):
        kind = msg[0]
        if kind == "progress":
            self.digits, self.active = msg[1], msg[2]
            if msg[3] == "paused":
                self.state = "paused"
                self._update_buttons()
        elif kind == "eta":
            self.eta, self.frac, self.eta_t = msg[1], msg[2], time.time()
        elif kind == "phase":
            self._log("مرحله‌ی نهایی: جذر، تقسیم، تبدیل به رقم و نوشتن فایل...")
            if len(msg) > 2:
                self.eta, self.frac, self.eta_t = msg[2], None, time.time()
        elif kind == "warning":
            self._log("هشدار: " + msg[1])
        elif kind == "saved":
            self._log(f"ذخیره شد: {msg[1]} ({msg[2]:,} رقم)")
        elif kind == "stopped":
            self.state = "idle"
            self._log(f"متوقف شد. پیشرفت ذخیره شد ({msg[1]:,} رقم تقریبی). "
                      "با START همان هدف ادامه داده می‌شود.")
            self._update_buttons()
        elif kind == "done":
            self.state = "idle"
            self._update_buttons()
            self._log(f"تمام شد: {msg[2]:,} رقم در {fmt_time(msg[3])} → {msg[1]}")
            messagebox.showinfo("پایان", f"محاسبه تمام شد.\n{msg[1]}")
        elif kind == "error":
            self.state = "idle"
            self._update_buttons()
            self._log("خطا: " + msg[1])

    def _refresh_stats(self):
        v = self.stat_vars
        state_txt = {"idle": "آماده", "running": "در حال محاسبه", "paused": "متوقف موقت",
                     "stopping": "در حال توقف"}[self.state]
        v["status"].set(state_txt)
        target = f" / {self.target:,}" if self.target else ""
        v["digits"].set(f"{self.digits:,}{target}")
        speed = self.digits / self.active if self.active > 0 else 0
        v["speed"].set(f"{speed:,.0f}")
        v["elapsed"].set(fmt_time(self.active))
        eta = None
        if self.eta is not None and self.state == "running":
            eta = max(0.0, self.eta - (time.time() - self.eta_t))   # شمارش معکوس بین پیام‌ها
        v["eta"].set(("≈ " + fmt_time(eta)) if eta is not None else "—")
        if self.frac is not None and self.state in ("running", "paused"):
            self.bar["value"] = min(100, 100 * self.frac)
        elif self.target:
            self.bar["value"] = min(100, 100 * self.digits / self.target)
        v["cpu"].set(f"{psutil.cpu_percent(None):.0f}%")
        ram = 0
        if self._alive():
            try:
                p = psutil.Process(self.proc.pid)
                for q in [p] + p.children(recursive=True):
                    ram += q.memory_info().rss
            except psutil.Error:
                pass
        v["ram"].set(f"{ram / 2**30:.2f} GB")
        if self.hw["gpu"] and time.time() - self._gpu_t > 2:
            self._gpu_t = time.time()
            g = hardware._gpu()
            if g:
                v["gpu"].set(f"استفاده {g['util']}% | VRAM {g['vram_used_mb']} / "
                             f"{g['vram_total_mb']} MB (محاسبه روی CPU است)")


if __name__ == "__main__":
    mp.freeze_support()
    root = tk.Tk()
    App(root)
    root.mainloop()
