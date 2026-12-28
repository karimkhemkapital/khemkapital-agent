"""Interface de bureau native Python (tkinter/ttk, 100 % locale, sans navigateur ni HTTP).

Chemin:
    cli.py ui -> launch_desktop() -> KhemkapitalAgentDesktopApp
        -> RoleEngine + FractalRouter + FractalAgent (run_pipeline en thread worker)
        -> ZurekPointerMembrane / Obsidian / IntrospectionController (I180)

Contrats:
    - Le préchauffage affiche les graphes CUDA effectivement actifs par rôle.
    - L'autorisation ponctuelle après blocage ``SecurityGuard`` est passée localement à ``run_pipeline()`` (thread-safe).
    - Aucune mutation de l'UI hors thread principal (file ``_post_ui``).
"""

from __future__ import annotations

import queue
import re
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Any, Callable

from agent.agent import FractalAgent
from agent.router import FractalRouter
from core.engine import RoleEngine
from core.runtime import MemorySnapshot, probe_memory, probe_ram

_BG = "#1e1e1e"
_PANEL = "#252526"
_PANEL_2 = "#2d2d30"
_BORDER = "#3e3e42"
_TEXT = "#e6e6e6"
_MUTED = "#9d9d9d"
_GREEN = "#3fb950"
_BLUE = "#4ea1ff"
_AMBER = "#d29922"
_RED = "#f85149"
_CODE_BG = "#141414"


class KhemkapitalAgentDesktopApp:
    """In-memory tkinter/ttk desktop window for the unified local runtime."""

    def __init__(
        self,
        engine: RoleEngine,
        router: FractalRouter,
        agent: FractalAgent,
        *,
        auto_warmup: bool = True,
        show_splash: bool = True,
        stores: list[Any] | None = None,
    ) -> None:
        self.engine = engine
        self.router = router
        self.agent = agent
        self._stores = list(stores or [])
        self._cancel_event = threading.Event()
        self._busy = False
        self._warming = False
        self._warmup_times: dict[str, str] = {}
        self._closing = False
        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._tok_count = 0
        self._tok_t0 = 0.0
        self._splash: tk.Toplevel | None = None
        self._splash_skipped = False
        self._main_shown = False
        self._splash_tick_job: str | None = None
        self._splash_active_role: str | None = None
        self._splash_active_idx = 0
        self._splash_total = 0
        self._splash_role_t0 = 0.0
        self._splash_spin = 0
        self._splash_last_vram = ""
        self._splash_error = ""

        self.root = tk.Tk()
        self.root.title("Khemkapital Agent — Local")
        self.root.geometry("920x680")
        self.root.minsize(640, 480)
        self.root.configure(bg=_BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_styles()
        self._build_layout()

        self._queue_job = self.root.after(40, self._drain_ui_queue)
        if auto_warmup and show_splash and self.engine.residency.role_table:
            self.root.withdraw()
            self._open_splash()
            self.root.after(120, self._run_splash_warmup)
        else:
            self._main_shown = True
            self._append_system("Prêt — écris ta demande ci-dessous.")
            if auto_warmup:
                self.root.after(200, self._run_background_warmup)

    def _post_ui(self, fn: Callable[[], None]) -> None:
        """Queue a callback to run safely on the Tk main thread."""
        if not self._closing:
            self._ui_queue.put(fn)

    def _drain_ui_queue(self) -> None:
        if self._closing:
            return
        try:
            while True:
                fn = self._ui_queue.get_nowait()
                try:
                    fn()
                except tk.TclError:
                    if self._closing:
                        return
        except queue.Empty:
            pass
        if not self._closing:
            self._queue_job = self.root.after(40, self._drain_ui_queue)

    def _open_splash(self) -> None:
        sp = tk.Toplevel(self.root)
        sp.title("Khemkapital Agent — Démarrage")
        w, h = 540, 380
        sw, sh = sp.winfo_screenwidth(), sp.winfo_screenheight()
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2)
        sp.geometry(f"{w}x{h}+{x}+{y}")
        sp.resizable(False, False)
        sp.configure(bg=_BG, highlightthickness=1, highlightbackground=_BORDER)
        sp.protocol("WM_DELETE_WINDOW", self._on_close)
        sp.lift()
        sp.attributes("-topmost", True)
        sp.focus_force()
        def _clear_topmost() -> None:
            try:
                if self._splash is sp and sp.winfo_exists():
                    sp.attributes("-topmost", False)
            except tk.TclError:
                pass
        self.root.after(400, _clear_topmost)

        wrap = tk.Frame(sp, bg=_BG, padx=28, pady=24)
        wrap.pack(fill="both", expand=True)

        tk.Label(wrap, text="●  Khemkapital Agent", bg=_BG, fg=_TEXT, font=("Segoe UI", 16, "bold"), anchor="w").pack(fill="x")
        tk.Label(wrap, text="Préchauffage local des modèles avant ouverture de l'interface", bg=_BG, fg=_MUTED, font=("Segoe UI", 9), anchor="w").pack(fill="x", pady=(2, 16))

        self._splash_step = tk.Label(wrap, text="Initialisation du moteur…", bg=_BG, fg=_BLUE, font=("Consolas", 9), anchor="w")
        self._splash_step.pack(fill="x", pady=(0, 6))

        self._splash_bar = ttk.Progressbar(wrap, style="VRAM.Horizontal.TProgressbar", maximum=100, value=0)
        self._splash_bar.pack(fill="x", pady=(0, 14))

        table = self.engine.residency.role_table
        order = sorted(table.keys(), key=lambda k: (table[k].priority, k))
        self._splash_role_labels: dict[str, tk.Label] = {}
        box = tk.Frame(wrap, bg=_PANEL, padx=12, pady=10, highlightthickness=1, highlightbackground=_BORDER)
        box.pack(fill="x", pady=(0, 14))
        for rk in order:
            lbl = tk.Label(box, text=f"○  {rk:<10} en attente", bg=_PANEL, fg=_MUTED, font=("Consolas", 9), anchor="w")
            lbl.pack(fill="x", pady=2)
            self._splash_role_labels[rk] = lbl

        self._splash_mem = tk.Label(wrap, text="", bg=_BG, fg=_MUTED, font=("Consolas", 8), anchor="w")
        self._splash_mem.pack(fill="x", pady=(0, 10))
        self._update_splash_mem(snap=probe_memory())

        btns = tk.Frame(wrap, bg=_BG)
        btns.pack(fill="x")
        self._splash_skip_btn = ttk.Button(btns, text="Passer", command=self._skip_splash)
        self._splash_skip_btn.pack(side="right", padx=(6, 0))
        ttk.Button(btns, text="Quitter", style="Red.TButton", command=self._on_close).pack(side="right")

        self._splash = sp
        self._splash_tick_job = self.root.after(250, self._tick_splash)

    def _update_splash_mem(self, *, snap: MemorySnapshot | None = None) -> None:
        """Update splash memory line without calling CUDA on the Tk main thread during active loads."""
        if self._splash is None:
            return
        if snap is not None:
            if snap.cuda_available and snap.vram_total > 0:
                v_used = max(0.0, (snap.vram_total - snap.vram_free) / 1073741824)
                v_tot = snap.vram_total / 1073741824
                self._splash_last_vram = f"VRAM {v_used:.2f}/{v_tot:.2f} GiB"
            else:
                self._splash_last_vram = "Mode CPU"
            r_tot_b, r_free_b = snap.ram_total, snap.ram_free
        else:
            r_tot_b, r_free_b = probe_ram()
        r_used = max(0.0, (r_tot_b - r_free_b) / 1073741824) if r_tot_b else 0.0
        r_tot = r_tot_b / 1073741824 if r_tot_b else 0.0
        v_txt = self._splash_last_vram or "VRAM …"
        self._splash_mem.configure(text=f"{v_txt}  ·  RAM {r_used:.1f}/{r_tot:.1f} GiB")

    def _tick_splash(self) -> None:
        """Lock-free 4 Hz heartbeat keeping the splash responsive with live elapsed seconds & RAM."""
        if self._closing or self._splash is None or self._main_shown:
            return
        if not self._splash_error and self._splash_active_role:
            spin = "|/-\\"[self._splash_spin % 4]
            self._splash_spin += 1
            dt = max(0.0, time.perf_counter() - self._splash_role_t0)
            rk = self._splash_active_role
            self._splash_step.configure(
                text=f"{spin}  Préchauffage {rk} ({self._splash_active_idx}/{self._splash_total})… {dt:.0f}s"
            )
            if rk in self._splash_role_labels:
                self._splash_role_labels[rk].configure(
                    text=f"{spin}  {rk:<10} chargement… {dt:.0f}s", fg=_AMBER
                )
        nonblock = self.engine.residency.try_snapshot_state()
        if nonblock is not None:
            mem = nonblock.get("memory") or {}
            if mem.get("cuda_available") and float(mem.get("vram_total_mib", 0)) > 0:
                vt = float(mem["vram_total_mib"]) / 1024.0
                vu = max(0.0, (float(mem["vram_total_mib"]) - float(mem["vram_free_mib"])) / 1024.0)
                self._splash_last_vram = f"VRAM {vu:.2f}/{vt:.2f} GiB"
        self._update_splash_mem(snap=None)
        self._splash_tick_job = self.root.after(250, self._tick_splash)

    def _skip_splash(self) -> None:
        self._splash_skipped = True
        self._cancel_event.set()
        self._reveal_main("Préchauffage ignoré — les modèles se chargeront à la demande.")

    def _reveal_main(self, startup_msg: str) -> None:
        if self._main_shown or self._closing:
            return
        self._main_shown = True
        if self._splash_tick_job is not None:
            try:
                self.root.after_cancel(self._splash_tick_job)
            except Exception:
                pass
            self._splash_tick_job = None
        if self._splash is not None:
            try:
                self._splash.destroy()
            except Exception:
                pass
            self._splash = None
        self.root.deiconify()
        self.root.lift()
        self._append_system(startup_msg)

    def _run_splash_warmup(self) -> None:
        table = self.engine.residency.role_table
        order = sorted(table.keys(), key=lambda k: (table[k].priority, k))
        total = max(1, len(order))
        self._warming = True
        self._splash_total = total
        self._splash_error = ""
        self._cancel_event.clear()

        def _worker() -> None:
            t_all = time.perf_counter()
            error_msg = ""
            try:
                for idx, rk in enumerate(order, 1):
                    if self._cancel_event.is_set() or self._closing:
                        break
                    pct_start = int(((idx - 1) / total) * 100)
                    role_t0 = time.perf_counter()
                    def _mark_start(r=rk, i=idx, p=pct_start, rt0=role_t0):
                        if self._splash is None:
                            return
                        self._splash_active_role = r
                        self._splash_active_idx = i
                        self._splash_role_t0 = rt0
                        self._splash_step.configure(text=f"Préchauffage {r} ({i}/{total})…")
                        self._splash_bar["value"] = p
                        if r in self._splash_role_labels:
                            self._splash_role_labels[r].configure(text=f"⟳  {r:<10} chargement…", fg=_AMBER)
                        self._update_splash_mem(snap=None)
                    self._post_ui(_mark_start)

                    res = self.engine.generate(
                        rk,
                        "OK",
                        max_new_tokens=2,
                        min_new_tokens=2,
                        scope=f"warmup:{rk}",
                        cancel_event=self._cancel_event,
                        use_chat_template=True,
                        enable_thinking=False,
                        do_sample=False,
                    )
                    dt = time.perf_counter() - role_t0
                    mode = res.receipt.get("mode", "")
                    self._warmup_times[rk] = f"préchauffé: {dt:.1f}s ({mode})"
                    pct_done = int((idx / total) * 100)
                    mem_snap = probe_memory()

                    def _mark_done(r=rk, d=dt, m=mode, p=pct_done, ms=mem_snap):
                        if self._splash is None:
                            return
                        if self._splash_active_role == r:
                            self._splash_active_role = None
                        self._splash_bar["value"] = p
                        if r in self._splash_role_labels:
                            self._splash_role_labels[r].configure(text=f"●  {r:<10} {d:.1f}s  ({m})", fg=_GREEN)
                        self._update_splash_mem(snap=ms)
                    self._post_ui(_mark_done)
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
            finally:
                elapsed = time.perf_counter() - t_all
                def _finish():
                    self._warming = False
                    self._splash_active_role = None
                    if self._closing or self._splash_skipped:
                        return
                    if error_msg:
                        self._splash_error = error_msg
                        if self._splash is not None:
                            self._splash_step.configure(text=f"Erreur : {error_msg}", fg=_RED, wraplength=480)
                            self._splash_skip_btn.configure(text="Continuer")
                        return
                    if self._cancel_event.is_set():
                        self._reveal_main("Préchauffage interrompu — prêt.")
                        return
                    graphs = [r for r, h in self.engine._handles.items() if h.decoder and h.decoder.graph is not None]
                    self._reveal_main(
                        f"Prêt — {len(order)} LLM préchauffés en {elapsed:.1f}s (graphes CUDA actifs : {', '.join(graphs) or 'aucun'})."
                    )
                self._post_ui(_finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", background=_PANEL, foreground=_TEXT, fieldbackground=_BG, bordercolor=_BORDER, font=("Segoe UI", 9))
        style.configure("TFrame", background=_PANEL)
        style.configure("Dark.TFrame", background=_BG)
        style.configure("TLabel", background=_PANEL, foreground=_TEXT)
        style.configure("Title.TLabel", background=_PANEL, foreground=_TEXT, font=("Segoe UI", 11, "bold"))
        style.configure("Mono.TLabel", background=_PANEL, foreground=_MUTED, font=("Consolas", 8))

        style.configure("TButton", background=_PANEL_2, foreground=_TEXT, bordercolor=_BORDER, padding=(8, 4))
        style.map("TButton", background=[("active", "#3a3a3e"), ("disabled", "#222224")], foreground=[("disabled", "#666666")])
        style.configure("Blue.TButton", background="#1f6feb", foreground="#ffffff", bordercolor="#388bfd", padding=(14, 6))
        style.map("Blue.TButton", background=[("active", "#388bfd"), ("disabled", "#1b365d")])
        style.configure("Red.TButton", background="#b62324", foreground="#ffffff", bordercolor="#f85149", padding=(14, 6))
        style.map("Red.TButton", background=[("active", "#da3633")])
        style.configure("VRAM.Horizontal.TProgressbar", troughcolor="#141414", background=_BLUE, bordercolor=_BORDER, thickness=8)

    def _build_layout(self) -> None:
        # Minimal header: title + live status dot
        hdr = ttk.Frame(self.root, padding=(14, 9))
        hdr.pack(side="top", fill="x")
        tk.Frame(self.root, height=1, bg=_BORDER).pack(side="top", fill="x")

        self._dot = tk.Label(hdr, text="●", fg=_GREEN, bg=_PANEL, font=("Segoe UI", 11))
        self._dot.pack(side="left", padx=(0, 6))
        ttk.Label(hdr, text="Khemkapital Agent", style="Title.TLabel").pack(side="left")

        self._status_lbl = ttk.Label(hdr, text="Prêt", style="Mono.TLabel")
        self._status_lbl.pack(side="right")

        # Full-width chat area
        main = ttk.Frame(self.root, style="Dark.TFrame")
        main.pack(side="top", fill="both", expand=True)

        chat_wrap = ttk.Frame(main, style="Dark.TFrame", padding=(12, 12, 12, 8))
        chat_wrap.pack(fill="both", expand=True)

        self._chat = tk.Text(
            chat_wrap, bg=_BG, fg=_TEXT, relief="flat", wrap="word",
            font=("Segoe UI", 10), state="disabled", padx=14, pady=12,
            highlightthickness=1, highlightbackground=_BORDER,
            selectbackground="#264f78", selectforeground=_TEXT,
        )
        sb = ttk.Scrollbar(chat_wrap, command=self._chat.yview)
        self._chat.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._chat.pack(side="left", fill="both", expand=True)

        self._chat.tag_configure("user_head", foreground=_BLUE, font=("Consolas", 9, "bold"), spacing1=10)
        self._chat.tag_configure("user_body", foreground=_TEXT, background="#1c2a3a", lmargin1=8, lmargin2=8, rmargin=8, spacing3=8)
        self._chat.tag_configure("bot_head", foreground=_GREEN, font=("Consolas", 9, "bold"), spacing1=10)
        self._chat.tag_configure("sys_body", foreground=_MUTED, font=("Consolas", 9), spacing1=4, spacing3=6)
        self._chat.tag_configure("err_head", foreground=_RED, font=("Consolas", 9, "bold"), spacing1=10)
        self._chat.tag_configure("err_body", foreground="#ffb3ad", spacing3=6)
        self._chat.tag_configure("i180_warn", foreground="#f0c674", background="#332a12", font=("Consolas", 9), spacing1=2, spacing3=4)
        self._chat.tag_configure("code", foreground="#d4d4d4", background=_CODE_BG, font=("Consolas", 9), lmargin1=14, lmargin2=14, spacing1=4, spacing3=4)
        self._chat.tag_configure("inline_code", foreground="#d4d4d4", background=_CODE_BG, font=("Consolas", 9))
        self._chat.tag_configure("bold", foreground=_TEXT, font=("Segoe UI", 10, "bold"))
        self._chat.tag_configure("steps", foreground=_MUTED, font=("Consolas", 8), lmargin1=10, lmargin2=10, spacing1=2, spacing3=6)

        # Clean bottom input bar (Envoyer <-> Stop)
        tk.Frame(self.root, height=1, bg=_BORDER).pack(side="bottom", fill="x")
        comp = ttk.Frame(self.root, padding=(12, 10))
        comp.pack(side="bottom", fill="x")

        self._prompt = tk.Text(
            comp, bg=_BG, fg=_TEXT, insertbackground=_TEXT, height=3,
            font=("Segoe UI", 10), relief="flat", wrap="word",
            highlightthickness=1, highlightbackground=_BORDER, padx=10, pady=8,
        )
        self._prompt.pack(side="left", fill="x", expand=True)
        self._prompt.bind("<Return>", self._on_enter)
        self._btn_undo = ttk.Button(comp, text="Annuler", command=self._on_undo)
        self._btn_undo.pack(side="left", fill="y", padx=(8, 0))
        self._btn_send = ttk.Button(comp, text="Envoyer", style="Blue.TButton", command=self._on_send_or_stop)
        self._btn_send.pack(side="left", fill="y", padx=(8, 0))
        self._last_blocked_prompt: str | None = None
        self._allow_bar: tk.Frame | None = None

    # --- Chat rendering helpers ---
    def _append_system(self, text: str) -> None:
        self._chat.configure(state="normal")
        self._chat.insert("end", text.strip() + "\n", "sys_body")
        self._chat.configure(state="disabled")
        self._chat.see("end")

    def _append_user(self, header: str, body: str) -> None:
        self._chat.configure(state="normal")
        title = f"TOI · {header}\n" if header else "TOI\n"
        self._chat.insert("end", title, "user_head")
        self._chat.insert("end", body.strip() + "\n", "user_body")
        self._chat.configure(state="disabled")
        self._chat.see("end")

    def _append_bot(self, header: str, body: str, steps_summary: str = "", is_err: bool = False) -> None:
        self._chat.configure(state="normal")
        self._chat.insert("end", header + "\n", "err_head" if is_err else "bot_head")
        if is_err:
            self._chat.insert("end", body.strip() + "\n", "err_body")
        else:
            txt = body or ""
            m = re.match(r"^(\[I180[^\n]*\])\n?", txt)
            if m:
                self._chat.insert("end", m.group(1) + "\n", "i180_warn")
                txt = txt[m.end():]
            parts = re.split(r"```(?:\w*)\n?([\s\S]*?)```", txt)
            for i, chunk in enumerate(parts):
                if not chunk:
                    continue
                if i % 2 == 1:
                    self._chat.insert("end", chunk.strip("\n") + "\n", "code")
                else:
                    for seg in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", chunk):
                        if not seg:
                            continue
                        if seg.startswith("**") and seg.endswith("**") and len(seg) > 4:
                            inner = seg[2:-2]
                            if inner.startswith("`") and inner.endswith("`") and len(inner) > 2:
                                self._chat.insert("end", inner[1:-1], ("bold", "inline_code"))
                            else:
                                self._chat.insert("end", inner, "bold")
                        elif seg.startswith("`") and seg.endswith("`") and len(seg) > 2:
                            self._chat.insert("end", seg[1:-1], "inline_code")
                        else:
                            self._chat.insert("end", seg)
            if not txt.endswith("\n"):
                self._chat.insert("end", "\n")
            if steps_summary:
                self._chat.insert("end", steps_summary.strip() + "\n", "steps")
        self._chat.configure(state="disabled")
        self._chat.see("end")

    # --- Actions (fully automatic multi-role routing) ---
    def _set_busy(self, on: bool, label: str = "") -> None:
        self._busy = on
        if on:
            self._btn_send.configure(text="Stop", style="Red.TButton")
        else:
            self._btn_send.configure(text="Envoyer", style="Blue.TButton")
        if label:
            self._status_lbl.configure(text=label)
        self._dot.configure(fg=(_AMBER if (on or self._warming) else _GREEN))

    def _on_enter(self, event):
        if event.state & 0x0001:  # Shift+Enter -> newline
            return None
        if not self._busy:
            self._on_send()
        return "break"

    def _on_tok(self, _tid: int) -> None:
        self._tok_count += 1
        n = self._tok_count
        if n == 1 or n % 20 == 0:
            dt = max(1e-3, time.perf_counter() - self._tok_t0)
            self._post_ui(lambda n=n, r=n/dt: self._status_lbl.configure(text=f"Réflexion… {n} tok ({r:.1f} tok/s)"))

    def _on_send_or_stop(self) -> None:
        if self._busy:
            self._cancel_event.set()
            self._status_lbl.configure(text="Arrêt demandé…")
            return
        self._on_send()

    def _on_undo(self) -> None:
        if self._busy or self._warming:
            return
        try:
            restored = self.agent.undo_last_edits(steps=1)
            if not restored:
                self._append_system("Aucune modification récente à annuler.")
            else:
                names = ", ".join(str(r.get("path", "")) for r in restored)
                self._append_system(f"Annulé (undo) : {names}")
        except Exception as exc:
            self._append_bot("ERREUR UNDO", f"{type(exc).__name__}: {exc}", is_err=True)

    def _clear_allow_bar(self) -> None:
        if self._allow_bar is not None:
            try:
                self._allow_bar.destroy()
            except tk.TclError:
                pass
            self._allow_bar = None

    def _show_allow_tainted_bar(self, prompt_text: str, reasons: tuple[str, ...] = ()) -> None:
        self._clear_allow_bar()
        self._last_blocked_prompt = prompt_text
        bar = tk.Frame(self.root, bg="#3a2d12", padx=12, pady=6, highlightthickness=1, highlightbackground=_AMBER)
        bar.pack(side="bottom", fill="x")
        detail = f" ({', '.join(reasons)})" if reasons else ""
        tk.Label(
            bar,
            text=f"⚠ Action bloquée par SecurityGuard{detail}.",
            bg="#3a2d12",
            fg=_TEXT,
            font=("Segoe UI", 9),
            wraplength=max(240, self.root.winfo_width() - 260),
            justify="left",
        ).pack(side="left")
        ttk.Button(bar, text="Ignorer", command=self._clear_allow_bar).pack(side="right", padx=(6, 0))
        ttk.Button(
            bar,
            text="Autoriser cette fois",
            style="Blue.TButton",
            command=lambda p=prompt_text: (self._clear_allow_bar(), self._on_send(override_prompt=p, allow_tainted_once=True)),
        ).pack(side="right")
        self._allow_bar = bar

    def _on_send(self, *, override_prompt: str | None = None, allow_tainted_once: bool = False) -> None:
        if self._busy or self._warming:
            return
        text = override_prompt if override_prompt is not None else self._prompt.get("1.0", "end").strip()
        if not text:
            return
        if override_prompt is None:
            self._prompt.delete("1.0", "end")
            self._clear_allow_bar()
        self._append_user("", text if not allow_tainted_once else f"{text} [autorisé]")
        self._cancel_event.clear()
        self._tok_count = 0
        self._tok_t0 = time.perf_counter()
        self._set_busy(True, "Réflexion…")

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                res = self.agent.run_pipeline(
                    text,
                    synthesize=True,
                    cancel_event=self._cancel_event,
                    on_token=self._on_tok,
                    allow_tainted_actions=(True if allow_tainted_once else None),
                )
                dt = time.perf_counter() - t0
                if res.stop_reason == "needs_clarification":
                    self._post_ui(lambda: self._append_bot("Précision requise", res.final_answer))
                    return
                hdr = f"{res.role} · {len(res.steps)} étape(s) · {dt:.1f}s"
                badges: list[str] = []
                ch_head = str(getattr(res, "chain_head", "") or "")
                rm_c = int(getattr(res, "r_minus_count", 0) or 0)
                has_proof = any(
                    s.tool_name in ("terminal", "chain_verify", "eval_math", "profile_table")
                    for s in res.steps
                )
                if ch_head:
                    if res.completed and rm_c == 0 and has_proof:
                        badges.append(f"[V sha={ch_head[:8]}]")
                    else:
                        badges.append(f"[chain={ch_head[:8]}]")
                if rm_c > 0:
                    badges.append(f"[R- {rm_c}]")
                cc_n = int(getattr(res, "council_runs", 0) or 0)
                if cc_n > 0:
                    badges.append(f"[Council x{cc_n}]")
                op_ck = getattr(res, "open_checklist", ()) or ()
                if op_ck:
                    badges.append(f"[Open {len(op_ck)}]")
                if badges:
                    hdr = f"{hdr} · {' '.join(badges)}"
                s_txt = "\n".join(
                    f"  [{s.step_idx}] {s.role}/{s.task_signature} cached={s.cached_tokens} replayed={s.replayed_tokens}"
                    + (f" evict={','.join(s.evict_roles)}" if s.evict_roles else "")
                    for s in res.steps
                )
                self._post_ui(lambda: self._append_bot(hdr, res.final_answer, steps_summary=s_txt))
                sec_blocked = bool(getattr(res, "blocked_by_security", False)) or any(
                    "SecurityGuard: blocked" in (s.tool_result or "") for s in res.steps
                )
                if not allow_tainted_once and sec_blocked:
                    self._post_ui(lambda p=text, r=res.tainted_reasons: self._show_allow_tainted_bar(p, r))
            except Exception as exc:
                self._post_ui(lambda e=exc: self._append_bot("ERREUR", f"{type(e).__name__}: {e}", is_err=True))
            finally:
                self._post_ui(lambda: self._set_busy(False, "Prêt"))

        threading.Thread(target=_worker, daemon=True).start()

    def _run_background_warmup(self) -> None:
        if self._warming or self._busy:
            return
        self._warming = True
        self._cancel_event.clear()
        self._dot.configure(fg=_AMBER)
        table = self.engine.residency.role_table
        order = sorted(table.keys(), key=lambda k: (table[k].priority, k))

        def _worker() -> None:
            try:
                for rk in order:
                    if self._cancel_event.is_set() or self._closing:
                        break
                    self._post_ui(lambda r=rk: self._status_lbl.configure(text=f"Préchauffage {r}…"))
                    t0 = time.perf_counter()
                    res = self.engine.generate(
                        rk,
                        "OK",
                        max_new_tokens=2,
                        min_new_tokens=2,
                        scope=f"warmup:{rk}",
                        cancel_event=self._cancel_event,
                        use_chat_template=True,
                        enable_thinking=False,
                        do_sample=False,
                    )
                    dt = time.perf_counter() - t0
                    self._warmup_times[rk] = f"préchauffé: {dt:.1f}s ({res.receipt.get('mode', '')})"
                msg = f"{len(order)} LLM préchauffés." if not self._cancel_event.is_set() else "Préchauffage interrompu."
                self._post_ui(lambda: self._append_system(msg))
            except Exception as exc:
                self._post_ui(lambda e=exc: self._append_bot("ERREUR WARMUP", f"{type(e).__name__}: {e}", is_err=True))
            finally:
                def _finish():
                    self._warming = False
                    self._dot.configure(fg=(_AMBER if self._busy else _GREEN))
                    self._status_lbl.configure(text="Prêt")
                self._post_ui(_finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_close(self) -> None:
        self._closing = True
        self._cancel_event.set()
        for job_attr in ("_queue_job", "_splash_tick_job"):
            job = getattr(self, job_attr, None)
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
        # Never block window closing on residency._lock while a model load is still running.
        if not (self._warming or self._busy):
            try:
                self.engine.unload_all()
            except Exception:
                pass
            for s in self._stores:
                try:
                    s.close()
                except Exception:
                    pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def launch_desktop(
    engine: RoleEngine,
    router: FractalRouter,
    agent: FractalAgent,
    *,
    auto_warmup: bool = True,
    show_splash: bool = True,
    stores: list[Any] | None = None,
) -> None:
    """Launch the native local tkinter/ttk desktop app with startup pre-warming splash screen."""
    app = KhemkapitalAgentDesktopApp(
        engine,
        router,
        agent,
        auto_warmup=auto_warmup,
        show_splash=show_splash,
        stores=stores,
    )
    app.run()
